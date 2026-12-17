// SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "tt/runtime/utils.h"
#include "tt/runtime/detail/common/logger.h"
#include "tt/runtime/detail/common/runtime_context.h"
#include "tt/runtime/types.h"

namespace tt::runtime::utils {

namespace detail {
template <typename FromTy, typename ToTy>
static void handleUncheckedBufferCast(const FromTy *oldBuffer, ToTy *newBuffer,
                                      int64_t numElements) {
  for (int64_t i = 0; i < numElements; ++i) {
    newBuffer[i] = static_cast<ToTy>(oldBuffer[i]);
  }
}

void handleBFloat16ToBool(const uint16_t *oldBuffer, bool *newBuffer,
                          int64_t numElements) {
  LOG_ASSERT(oldBuffer && newBuffer, "Buffer pointers must not be null");
  for (int64_t i = 0; i < numElements; ++i) {
    newBuffer[i] =
        oldBuffer[i] !=
        0; // 0 in bfloat16 is also 00000000 00000000, just as in uint16_t
  }
}

void handleBoolToBFloat16(const bool *oldBuffer, uint16_t *newBuffer,
                          int64_t numElements) {
  LOG_ASSERT(oldBuffer && newBuffer, "Buffer pointers must not be null");
  LOG_ASSERT(sizeof(bool) == 1, "bool must be 1 byte");

  for (int64_t i = 0; i < numElements; ++i) {
    newBuffer[i] = oldBuffer[i]
                       ? 0x3f80
                       : 0; // 0x3f80 is the bfloat16 representation of 1.0
  }
}

void handleFloat16ToBFloat16(const uint16_t *oldBuffer, uint16_t *newBuffer,
                             int64_t numElements) {
  LOG_ASSERT(oldBuffer && newBuffer, "Buffer pointers must not be null");

  for (int64_t i = 0; i < numElements; ++i) {
    uint16_t f16 = oldBuffer[i];

    // Decompose float16
    uint16_t sign = (f16 >> 15) & 0x1;
    uint16_t exponent = (f16 >> 10) & 0x1F;
    uint16_t mantissa = f16 & 0x3FF;

    // Short-circuit Inf and NaN before rounding so NaN payloads cannot round
    // into Infinity or wrap across 32-bit addition into signed zero.
    if (exponent == 0x1F) {
      newBuffer[i] = static_cast<uint16_t>((sign << 15) | 0x7F80 |
                                           ((mantissa != 0) ? 0x0040 : 0));
      continue;
    }

    uint32_t f32Bits = 0;

    if (exponent == 0) {
      if (mantissa == 0) {
        // Zero
        f32Bits = static_cast<uint32_t>(sign) << 31;
      } else {
        // Subnormal float16 -> normalize to normal float32
        int32_t shift = 0;
        while ((mantissa & 0x400) == 0) {
          mantissa <<= 1;
          ++shift;
        }
        mantissa &= 0x3FF; // Remove the leading 1

        int32_t exp32 = (1 - shift) - 15 + 127;
        f32Bits = (static_cast<uint32_t>(sign) << 31) |
                  (static_cast<uint32_t>(exp32) << 23) |
                  (static_cast<uint32_t>(mantissa) << 13);
      }
    } else {
      // Normalized number
      int32_t exp32 = static_cast<int32_t>(exponent) - 15 + 127;
      f32Bits = (static_cast<uint32_t>(sign) << 31) |
                (static_cast<uint32_t>(exp32) << 23) |
                (static_cast<uint32_t>(mantissa) << 13);
    }

    // Convert float32 bits to bfloat16 with rounding-to-nearest-even
    uint32_t lsb = (f32Bits >> 16) & 1;
    uint32_t roundingBias = 0x7FFF + lsb;
    f32Bits += roundingBias;

    uint16_t bfloat16 = static_cast<uint16_t>(f32Bits >> 16);
    newBuffer[i] = bfloat16;
  }
}

void handleBFloat16ToFloat16(const uint16_t *oldBuffer, uint16_t *newBuffer,
                             int64_t numElements) {
  LOG_ASSERT(oldBuffer && newBuffer, "Buffer pointers must not be null");
  for (int64_t i = 0; i < numElements; ++i) {
    uint16_t bf16Bits = oldBuffer[i];

    // Extract components from bfloat16
    uint16_t sign = (bf16Bits >> 15) & 0x1;
    uint16_t exponent = (bf16Bits >> 7) & 0xFF;
    uint16_t mantissa = bf16Bits & 0x7F;

    // Convert to float16
    if (exponent == 0) {
      // Zero or bfloat16 subnormal (magnitude < 2^-126 << 2^-25)
      newBuffer[i] = static_cast<uint16_t>(sign << 15);
    } else if (exponent == 0xFF) {
      // Infinity or NaN
      newBuffer[i] = static_cast<uint16_t>((sign << 15) | 0x7C00 |
                                           ((mantissa != 0) ? 0x200 : 0));
    } else {
      // Normal bfloat16: adjust exponent bias (bfloat16 127 -> float16 15)
      int32_t newExponent = static_cast<int32_t>(exponent) - 127 + 15;

      if (newExponent <= 0) {
        // Float16 subnormal range: value / 2^-24 = (0x80 | mantissa) *
        // 2^(newExponent + 2).
        uint32_t sig = 0x80u | mantissa;
        int32_t rightShift = -2 - newExponent;
        if (rightShift <= 0) {
          // Exact shift left (0, 1, or 2 bits) into float16 subnormal mantissa
          uint32_t subnormalMantissa =
              sig << static_cast<uint32_t>(-rightShift);
          newBuffer[i] =
              static_cast<uint16_t>((sign << 15) | subnormalMantissa);
        } else if (rightShift <= 8) {
          // Round-to-nearest-even right shift into float16 subnormal mantissa
          uint32_t shift = static_cast<uint32_t>(rightShift);
          uint32_t quotient = sig >> shift;
          uint32_t remainder = sig & ((1u << shift) - 1u);
          uint32_t half = 1u << (shift - 1);
          if (remainder > half || (remainder == half && (quotient & 1u))) {
            ++quotient;
          }
          newBuffer[i] = static_cast<uint16_t>((sign << 15) | quotient);
        } else {
          // Magnitude < 2^-25: underflows to signed zero
          newBuffer[i] = static_cast<uint16_t>(sign << 15);
        }
      } else if (newExponent >= 31) {
        // Overflow to infinity
        newBuffer[i] = static_cast<uint16_t>((sign << 15) | 0x7C00);
      } else {
        // Extend mantissa from 7 bits to 10 bits (always exact)
        uint16_t extendedMantissa = static_cast<uint16_t>(mantissa << 3);
        newBuffer[i] = static_cast<uint16_t>(
            (sign << 15) | (newExponent << 10) | extendedMantissa);
      }
    }
  }
}
} // namespace detail

std::shared_ptr<void> mallocShared(const size_t size) {
  return std::shared_ptr<void>(std::malloc(size), std::free);
}

std::shared_ptr<void> callocShared(const size_t size) {
  return std::shared_ptr<void>(std::calloc(size, 1), std::free);
}

std::uint32_t dataTypeElementSize(::tt::target::DataType dataType) {
  switch (dataType) {
  case ::tt::target::DataType::Float64:
  case ::tt::target::DataType::Int64:
  case ::tt::target::DataType::UInt64:
    return 8;
  case ::tt::target::DataType::Float32:
  case ::tt::target::DataType::UInt32:
  case ::tt::target::DataType::Int32:
    return 4;
  case ::tt::target::DataType::Float16:
  case ::tt::target::DataType::BFloat16:
  case ::tt::target::DataType::UInt16:
  case ::tt::target::DataType::Int16:
    return 2;
  case ::tt::target::DataType::UInt8:
  case ::tt::target::DataType::Int8:
  case ::tt::target::DataType::Bool:
    return 1;
  default:
    LOG_FATAL("Unsupported element size for data type");
    return 0;
  }
}

bool isBlockFormatDataType(::tt::target::DataType dataType) {
  switch (dataType) {
  case ::tt::target::DataType::BFP_Float8:
  case ::tt::target::DataType::BFP_BFloat8:
  case ::tt::target::DataType::BFP_Float4:
  case ::tt::target::DataType::BFP_BFloat4:
  case ::tt::target::DataType::BFP_Float2:
  case ::tt::target::DataType::BFP_BFloat2:
    return true;
  default:
    return false;
  }
}

uint64_t blockFormatTileSizeBytes(::tt::target::DataType dataType) {
  // BFP formats are only valid for 32x32 tiles.
  constexpr uint64_t kTileElements = 32 * 32;
  constexpr uint64_t kBfpExpGroupSize = 16;
  constexpr uint64_t kBfpExpBytesPerTile = kTileElements / kBfpExpGroupSize;

  auto tileSizeBytes = [](uint64_t mantissaBits) {
    return (kTileElements * mantissaBits) / 8 + kBfpExpBytesPerTile;
  };

  switch (dataType) {
  case ::tt::target::DataType::BFP_Float8:
  case ::tt::target::DataType::BFP_BFloat8:
    return tileSizeBytes(8);
  case ::tt::target::DataType::BFP_Float4:
  case ::tt::target::DataType::BFP_BFloat4:
    return tileSizeBytes(4);
  case ::tt::target::DataType::BFP_Float2:
  case ::tt::target::DataType::BFP_BFloat2:
    return tileSizeBytes(2);
  default:
    LOG_FATAL("Not a block format data type");
    return 0;
  }
}

bool isSupportedDataType(::tt::target::DataType dataType) {
  switch (dataType) {
  case ::tt::target::DataType::Float32:
  case ::tt::target::DataType::BFloat16:
  case ::tt::target::DataType::BFP_Float8:
  case ::tt::target::DataType::BFP_BFloat8:
  case ::tt::target::DataType::BFP_Float4:
  case ::tt::target::DataType::BFP_BFloat4:
  case ::tt::target::DataType::BFP_Float2:
  case ::tt::target::DataType::BFP_BFloat2:
  case ::tt::target::DataType::UInt32:
  case ::tt::target::DataType::UInt16:
  case ::tt::target::DataType::UInt8:
  case ::tt::target::DataType::Int32:
    return true;
  case ::tt::target::DataType::Float16:
  case ::tt::target::DataType::Float64:
  case ::tt::target::DataType::Int64:
  case ::tt::target::DataType::UInt64:
  case ::tt::target::DataType::Int16:
  case ::tt::target::DataType::Int8:
  case ::tt::target::DataType::Bool:
    return false;
  }
}

bool isIntegerDataType(::tt::target::DataType dataType) {
  switch (dataType) {
  case ::tt::target::DataType::Int64:
  case ::tt::target::DataType::Int32:
  case ::tt::target::DataType::Int16:
  case ::tt::target::DataType::Int8:
  case ::tt::target::DataType::UInt64:
  case ::tt::target::DataType::UInt32:
  case ::tt::target::DataType::UInt16:
  case ::tt::target::DataType::UInt8:
    return true;
  default:
    return false;
  }
}

bool isUnsignedIntegerDataType(::tt::target::DataType dataType) {
  switch (dataType) {
  case ::tt::target::DataType::UInt64:
  case ::tt::target::DataType::UInt32:
  case ::tt::target::DataType::UInt16:
  case ::tt::target::DataType::UInt8:
    return true;
  default:
    return false;
  }
}

::tt::target::DataType
getUnsupportedDataTypeAlias(::tt::target::DataType unsupportedDataType) {
  switch (unsupportedDataType) {
  case ::tt::target::DataType::Float64:
    return ::tt::target::DataType::Float32;
  case ::tt::target::DataType::Int64:
    return ::tt::target::DataType::Int32;
  case ::tt::target::DataType::UInt64:
    return ::tt::target::DataType::UInt32;
  case ::tt::target::DataType::Int16:
    return ::tt::target::DataType::UInt16;
  case ::tt::target::DataType::Int8:
    return ::tt::target::DataType::UInt8;
  case ::tt::target::DataType::Bool:
    return ::tt::target::DataType::BFloat16;
  case ::tt::target::DataType::Float16:
    return ::tt::target::DataType::BFloat16;
  default:
    LOG_FATAL(
        "The data type: " +
        std::string(target::EnumNameDataType(unsupportedDataType)) +
        " is either supported and thus needs no alias OR it is not supported "
        "and is not accounted for in this function (that would be a bug).");
  }
}

void handleBufferCast(const void *oldBuffer, void *newBuffer,
                      target::DataType oldDataType,
                      target::DataType newDataType, int64_t numElements) {
  if (!oldBuffer || !newBuffer) {
    throw std::runtime_error("Buffer pointers must not be null");
  }
  if (oldDataType == newDataType) {
    std::memcpy(newBuffer, oldBuffer,
                numElements * dataTypeElementSize(oldDataType));
    return;
  }

  if (oldDataType == tt::target::DataType::Int64 &&
      newDataType == tt::target::DataType::Int32) {
    detail::handleIntegerBufferCast<int64_t, int32_t>(
        static_cast<const int64_t *>(oldBuffer),
        static_cast<int32_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::Int32 &&
             newDataType == tt::target::DataType::Int64) {
    detail::handleIntegerBufferCast<int32_t, int64_t>(
        static_cast<const int32_t *>(oldBuffer),
        static_cast<int64_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::UInt64 &&
             newDataType == tt::target::DataType::UInt32) {
    detail::handleIntegerBufferCast<uint64_t, uint32_t>(
        static_cast<const uint64_t *>(oldBuffer),
        static_cast<uint32_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::UInt32 &&
             newDataType == tt::target::DataType::UInt64) {
    detail::handleIntegerBufferCast<uint32_t, uint64_t>(
        static_cast<const uint32_t *>(oldBuffer),
        static_cast<uint64_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::UInt32 &&
             newDataType == tt::target::DataType::Int64) {
    detail::handleIntegerBufferCast<uint32_t, int64_t>(
        static_cast<const uint32_t *>(oldBuffer),
        static_cast<int64_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::Int16 &&
             newDataType == tt::target::DataType::UInt16) {
    detail::handleIntegerBufferCast<int16_t, uint16_t>(
        static_cast<const int16_t *>(oldBuffer),
        static_cast<uint16_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::UInt16 &&
             newDataType == tt::target::DataType::Int16) {
    detail::handleIntegerBufferCast<uint16_t, int16_t>(
        static_cast<const uint16_t *>(oldBuffer),
        static_cast<int16_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::Int8 &&
             newDataType == tt::target::DataType::UInt8) {
    detail::handleIntegerBufferCast<int8_t, uint8_t>(
        static_cast<const int8_t *>(oldBuffer),
        static_cast<uint8_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::UInt8 &&
             newDataType == tt::target::DataType::Int8) {
    detail::handleIntegerBufferCast<uint8_t, int8_t>(
        static_cast<const uint8_t *>(oldBuffer),
        static_cast<int8_t *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::Float32 &&
             newDataType == tt::target::DataType::Float64) {
    detail::handleUncheckedBufferCast<float, double>(
        static_cast<const float *>(oldBuffer), static_cast<double *>(newBuffer),
        numElements);
  } else if (oldDataType == tt::target::DataType::Float64 &&
             newDataType == tt::target::DataType::Float32) {
    detail::handleUncheckedBufferCast<double, float>(
        static_cast<const double *>(oldBuffer), static_cast<float *>(newBuffer),
        numElements);
  } else if (oldDataType == tt::target::DataType::BFloat16 &&
             newDataType == tt::target::DataType::Bool) {
    detail::handleBFloat16ToBool(static_cast<const uint16_t *>(oldBuffer),
                                 static_cast<bool *>(newBuffer), numElements);
  } else if (oldDataType == tt::target::DataType::Bool &&
             newDataType == tt::target::DataType::BFloat16) {
    detail::handleBoolToBFloat16(static_cast<const bool *>(oldBuffer),
                                 static_cast<uint16_t *>(newBuffer),
                                 numElements);
  } else if (oldDataType == tt::target::DataType::Float16 &&
             newDataType == tt::target::DataType::BFloat16) {
    detail::handleFloat16ToBFloat16(static_cast<const uint16_t *>(oldBuffer),
                                    static_cast<uint16_t *>(newBuffer),
                                    numElements);
  } else if (oldDataType == tt::target::DataType::BFloat16 &&
             newDataType == tt::target::DataType::Float16) {
    detail::handleBFloat16ToFloat16(static_cast<const uint16_t *>(oldBuffer),
                                    static_cast<uint16_t *>(newBuffer),
                                    numElements);
  } else {
    throw std::runtime_error(
        "Unhandled buffer cast case: From " +
        std::string(target::EnumNameDataType(oldDataType)) + " to " +
        std::string(target::EnumNameDataType(newDataType)));
  }
}

void logMemoryStateIfNeeded(
    const std::function<std::unordered_map<tt::runtime::MemoryBufferType,
                                           tt::runtime::MemoryView>(
        tt::runtime::Device)> &getMemoryView,
    tt::runtime::Device device, ::tt::runtime::MemoryLogLevel level,
    std::string_view prefix) {
  constexpr std::array<tt::runtime::MemoryBufferType, 4> MEMORY_TYPES = {
      tt::runtime::MemoryBufferType::DRAM, tt::runtime::MemoryBufferType::L1,
      tt::runtime::MemoryBufferType::L1_SMALL,
      tt::runtime::MemoryBufferType::TRACE};

  ::tt::runtime::MemoryLogLevel currentLogLevel =
      ::tt::runtime::RuntimeContext::instance().getMemoryLogLevel();

  if (!(currentLogLevel & level)) {
    return;
  }

  auto memoryState = getMemoryView(device);

  if (!prefix.empty()) {
    LOG_INFO(prefix);
  }

  for (const auto &memoryType : MEMORY_TYPES) {
    LOG_INFO("Device ", toString(memoryType),
             " memory state: ", memoryState.at(memoryType).toString());
  }
}

} // namespace tt::runtime::utils
