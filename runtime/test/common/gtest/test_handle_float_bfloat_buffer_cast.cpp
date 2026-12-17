// SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "tt/runtime/utils.h"
#include <gtest/gtest.h>

TEST(HandleFloat16ToBfloat16BufferCast, SanityFloat16ToBfloat16) {
  uint16_t float16_neg_one = 0xBC00;
  uint16_t bfloat16_neg_one = 0xBF80;
  uint16_t float_buffer[] = {float16_neg_one, 0, float16_neg_one};
  uint16_t bfloat_buffer[] = {0, 0, 0};
  tt::runtime::utils::detail::handleFloat16ToBFloat16(float_buffer,
                                                      bfloat_buffer, 3);

  EXPECT_EQ(bfloat_buffer[0], bfloat16_neg_one);
  EXPECT_EQ(bfloat_buffer[1], 0);
  EXPECT_EQ(bfloat_buffer[2], bfloat16_neg_one);
}

TEST(HandleFloat16ToBfloat16BufferCast, SanityBFloat16ToFloat16) {
  uint16_t float16_neg_one = 0xBC00;
  uint16_t bfloat16_neg_one = 0xBF80;
  uint16_t bfloat_buffer[] = {bfloat16_neg_one, 0, bfloat16_neg_one};
  uint16_t float_buffer[] = {0, 0, 0};
  tt::runtime::utils::detail::handleBFloat16ToFloat16(bfloat_buffer,
                                                      float_buffer, 3);

  EXPECT_EQ(float_buffer[0], float16_neg_one);
  EXPECT_EQ(float_buffer[1], 0);
  EXPECT_EQ(float_buffer[2], float16_neg_one);
}

TEST(HandleFloat16ToBfloat16BufferCast, HandleFloat16Max) {
  uint16_t bfloat16_from_float16_max = 0x4780; // = 65504.0f
  uint16_t bfloat16_from_float16_min = 0xc780; // = -65504.0f
  uint16_t float16_max = 0x7BFF;               // +65504.0
  uint16_t float16_min = 0xFBFF;               // -65504.0
  uint16_t float_buffer[] = {float16_min, float16_max};
  uint16_t bfloat_buffer[] = {0, 0};
  tt::runtime::utils::detail::handleFloat16ToBFloat16(float_buffer,
                                                      bfloat_buffer, 2);

  EXPECT_EQ(bfloat_buffer[0], bfloat16_from_float16_min);
  EXPECT_EQ(bfloat_buffer[1], bfloat16_from_float16_max);
}

TEST(HandleFloat16ToBfloat16BufferCast, Float16ToBFloat16PreservesNaNsAndInfs) {
  // Specific edge cases: quiet NaN, signaling NaN with low payload, max
  // positive/negative NaN payloads that previously rounded into Inf or +-0,
  // and signed infinities.
  const uint16_t inputs[] = {0x7E00, 0x7C01, 0x7FFF, 0xFE00,
                             0xFC01, 0xFFFF, 0x7C00, 0xFC00};
  const uint16_t expected[] = {0x7FC0, 0x7FC0, 0x7FC0, 0xFFC0,
                               0xFFC0, 0xFFC0, 0x7F80, 0xFF80};
  uint16_t outputs[8] = {};
  tt::runtime::utils::detail::handleFloat16ToBFloat16(inputs, outputs, 8);

  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(outputs[i], expected[i]);
  }

  // Exhaustively verify all 2,046 float16 NaN bit patterns stay quiet bf16
  // NaNs with sign preserved.
  for (uint32_t v = 0; v < 65536; ++v) {
    uint16_t f16 = static_cast<uint16_t>(v);
    if (((f16 >> 10) & 0x1F) == 0x1F && (f16 & 0x3FF) != 0) {
      uint16_t bf16 = 0;
      tt::runtime::utils::detail::handleFloat16ToBFloat16(&f16, &bf16, 1);
      uint16_t sign = f16 & 0x8000;
      EXPECT_EQ(bf16, static_cast<uint16_t>(sign | 0x7FC0));
    }
  }
}

TEST(HandleFloat16ToBfloat16BufferCast, BFloat16ToFloat16SubnormalsAndRNE) {
  // Exact subnormal conversions, round-to-nearest-even ties, subnormal
  // round-up from (2^-25, 2^-24), signed zeros, and underflow.
  const uint16_t inputs[] = {
      0x3800, // 2^-15 (exact f16 subnormal 0x0200)
      0x37FF, // 2^-15 - 2^-23 (exact f16 subnormal 0x01FE)
      0x3700, // 2^-17 (exact f16 subnormal 0x0080)
      0x3380, // 2^-24 (exact min f16 subnormal 0x0001)
      0x3301, // (1 + 1/128) * 2^-25 > half min subnormal -> rounds up to 0x0001
      0x3300, // 2^-25 == exact tie between 0 and 2^-24 -> rounds to even 0x0000
      0xB301, // -(1 + 1/128) * 2^-25 -> rounds to -0x0001 (0x8001)
      0xB300, // -2^-25 -> rounds to even -0.0 (0x8000)
      0x3681, // (1 + 1/128) * 2^-18 = 64.5 * 2^-24 -> tie to even 64 (0x0040)
      0x3683, // (1 + 3/128) * 2^-18 = 65.5 * 2^-24 -> tie to even 66 (0x0042)
      0x0001, // bf16 subnormal -> +0.0 (0x0000)
      0x8001, // -bf16 subnormal -> -0.0 (0x8000)
      0x7FC1, // bf16 NaN -> quiet f16 NaN (0x7E00)
      0xFFC1, // -bf16 NaN -> negative quiet f16 NaN (0xFE00)
  };
  const uint16_t expected[] = {
      0x0200, 0x01FE, 0x0080, 0x0001, 0x0001, 0x0000, 0x8001,
      0x8000, 0x0040, 0x0042, 0x0000, 0x8000, 0x7E00, 0xFE00,
  };
  constexpr int64_t kCount = sizeof(inputs) / sizeof(inputs[0]);
  uint16_t outputs[kCount] = {};
  tt::runtime::utils::detail::handleBFloat16ToFloat16(inputs, outputs, kCount);

  for (int64_t i = 0; i < kCount; ++i) {
    EXPECT_EQ(outputs[i], expected[i]);
  }
}
