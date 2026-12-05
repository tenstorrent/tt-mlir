// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: ttmlir-opt --ttir-fusing %s | FileCheck %s

// =========================================================================
// Pattern 1: rotate_half RoPE
// =========================================================================

// Basic rotate_half with 4D broadcast cos/sin.
// CHECK-LABEL: @rope_rotate_half_basic
// CHECK: "ttcore.composite"
// CHECK-SAME: composite_name = "rotary_embedding"
module {
  func.func @rope_rotate_half_basic(%x: tensor<1x32x128x64xbf16>, %cos: tensor<1x1x128x64xbf16>, %sin: tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %x_cos = "ttir.multiply"(%x, %cos_bc) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>

    %x_hi = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [1:i32, 32:i32, 128:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x128x64xbf16>) -> tensor<1x32x128x32xbf16>
    %neg_hi = "ttir.neg"(%x_hi) : (tensor<1x32x128x32xbf16>) -> tensor<1x32x128x32xbf16>
    %x_lo = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 32:i32, 128:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x128x64xbf16>) -> tensor<1x32x128x32xbf16>
    %rotated = "ttir.concat"(%neg_hi, %x_lo) <{dim = 3 : si32}> : (tensor<1x32x128x32xbf16>, tensor<1x32x128x32xbf16>) -> tensor<1x32x128x64xbf16>

    %sin_bc = "ttir.broadcast"(%sin) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %rot_sin = "ttir.multiply"(%rotated, %sin_bc) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %result = "ttir.add"(%x_cos, %rot_sin) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    return %result : tensor<1x32x128x64xbf16>
  }
}

// Commuted add: sin branch on LHS.
// CHECK-LABEL: @rope_rotate_half_commuted_add
// CHECK: "ttcore.composite"
module {
  func.func @rope_rotate_half_commuted_add(%x: tensor<1x32x128x64xbf16>, %cos: tensor<1x1x128x64xbf16>, %sin: tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %x_cos = "ttir.multiply"(%x, %cos_bc) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>

    %x_hi = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [1:i32, 32:i32, 128:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x128x64xbf16>) -> tensor<1x32x128x32xbf16>
    %neg_hi = "ttir.neg"(%x_hi) : (tensor<1x32x128x32xbf16>) -> tensor<1x32x128x32xbf16>
    %x_lo = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 32:i32, 128:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x128x64xbf16>) -> tensor<1x32x128x32xbf16>
    %rotated = "ttir.concat"(%neg_hi, %x_lo) <{dim = 3 : si32}> : (tensor<1x32x128x32xbf16>, tensor<1x32x128x32xbf16>) -> tensor<1x32x128x64xbf16>

    %sin_bc = "ttir.broadcast"(%sin) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %rot_sin = "ttir.multiply"(%rotated, %sin_bc) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>

    %result = "ttir.add"(%rot_sin, %x_cos) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    return %result : tensor<1x32x128x64xbf16>
  }
}

// Commuted multiply: cos * x instead of x * cos.
// CHECK-LABEL: @rope_rotate_half_commuted_multiply
// CHECK: "ttcore.composite"
module {
  func.func @rope_rotate_half_commuted_multiply(%x: tensor<1x32x128x64xbf16>, %cos: tensor<1x1x128x64xbf16>, %sin: tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %x_cos = "ttir.multiply"(%cos_bc, %x) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>

    %x_hi = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [1:i32, 32:i32, 128:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x128x64xbf16>) -> tensor<1x32x128x32xbf16>
    %neg_hi = "ttir.neg"(%x_hi) : (tensor<1x32x128x32xbf16>) -> tensor<1x32x128x32xbf16>
    %x_lo = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 32:i32, 128:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x128x64xbf16>) -> tensor<1x32x128x32xbf16>
    %rotated = "ttir.concat"(%neg_hi, %x_lo) <{dim = 3 : si32}> : (tensor<1x32x128x32xbf16>, tensor<1x32x128x32xbf16>) -> tensor<1x32x128x64xbf16>

    %sin_bc = "ttir.broadcast"(%sin) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %rot_sin = "ttir.multiply"(%sin_bc, %rotated) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    %result = "ttir.add"(%x_cos, %rot_sin) : (tensor<1x32x128x64xbf16>, tensor<1x32x128x64xbf16>) -> tensor<1x32x128x64xbf16>
    return %result : tensor<1x32x128x64xbf16>
  }
}

// 3D cos/sin with reshape + broadcast TM chain.
// CHECK-LABEL: @rope_rotate_half_3d_reshape
// CHECK: "ttcore.composite"
module {
  func.func @rope_rotate_half_3d_reshape(%x: tensor<1x32x1024x64xbf16>, %sin: tensor<1x1024x64xbf16>, %cos: tensor<1x1024x64xbf16>) -> tensor<1x32x1024x64xbf16> {
    %cos4d = "ttir.reshape"(%cos) <{shape = [1 : i32, 1 : i32, 1024 : i32, 64 : i32]}> : (tensor<1x1024x64xbf16>) -> tensor<1x1x1024x64xbf16>
    %cos_bc = "ttir.broadcast"(%cos4d) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x1024x64xbf16>) -> tensor<1x32x1024x64xbf16>
    %x_cos = "ttir.multiply"(%x, %cos_bc) : (tensor<1x32x1024x64xbf16>, tensor<1x32x1024x64xbf16>) -> tensor<1x32x1024x64xbf16>

    %x_hi = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [1:i32, 32:i32, 1024:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x1024x64xbf16>) -> tensor<1x32x1024x32xbf16>
    %neg_hi = "ttir.neg"(%x_hi) : (tensor<1x32x1024x32xbf16>) -> tensor<1x32x1024x32xbf16>
    %x_lo = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 32:i32, 1024:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x32x1024x64xbf16>) -> tensor<1x32x1024x32xbf16>
    %rotated = "ttir.concat"(%neg_hi, %x_lo) <{dim = 3 : si32}> : (tensor<1x32x1024x32xbf16>, tensor<1x32x1024x32xbf16>) -> tensor<1x32x1024x64xbf16>

    %sin4d = "ttir.reshape"(%sin) <{shape = [1 : i32, 1 : i32, 1024 : i32, 64 : i32]}> : (tensor<1x1024x64xbf16>) -> tensor<1x1x1024x64xbf16>
    %sin_bc = "ttir.broadcast"(%sin4d) <{broadcast_dimensions = array<i64: 1, 32, 1, 1>}> : (tensor<1x1x1024x64xbf16>) -> tensor<1x32x1024x64xbf16>
    %rot_sin = "ttir.multiply"(%rotated, %sin_bc) : (tensor<1x32x1024x64xbf16>, tensor<1x32x1024x64xbf16>) -> tensor<1x32x1024x64xbf16>

    %result = "ttir.add"(%x_cos, %rot_sin) : (tensor<1x32x1024x64xbf16>, tensor<1x32x1024x64xbf16>) -> tensor<1x32x1024x64xbf16>
    return %result : tensor<1x32x1024x64xbf16>
  }
}

// Self-concatenated caches broadcast over different leading dimensions.
// CHECK-LABEL: func.func @rope_rotate_half_self_concat_mixed_shapes(
// CHECK: "ttcore.composite"
// CHECK-SAME: composite_name = "rotary_embedding"
// CHECK-SAME: decomposition = @[[DECOMP:rotary_embedding_decomp_[0-9]+]]
// CHECK: func.func private @[[DECOMP]](
// CHECK: "ttir.slice_static"(%arg1)
// CHECK-SAME: ends = [1 : i32, 2 : i32, 1 : i32, 4 : i32]
// CHECK-SAME: -> tensor<1x2x1x4xf32>
// CHECK: "ttir.slice_static"(%arg2)
// CHECK-SAME: ends = [1 : i32, 1 : i32, 4 : i32, 4 : i32]
// CHECK-SAME: -> tensor<1x1x4x4xf32>
module {
  func.func @rope_rotate_half_self_concat_mixed_shapes(
      %x: tensor<1x2x4x8xf32>, %cos_h: tensor<1x2x1x4xf32>,
      %sin_h: tensor<1x1x4x4xf32>) -> tensor<1x2x4x8xf32> {
    %cos = "ttir.concat"(%cos_h, %cos_h) <{dim = 3 : si32}> : (tensor<1x2x1x4xf32>, tensor<1x2x1x4xf32>) -> tensor<1x2x1x8xf32>
    %sin = "ttir.concat"(%sin_h, %sin_h) <{dim = 3 : si32}> : (tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>) -> tensor<1x1x4x8xf32>

    %lo = "ttir.slice_static"(%x) <{begins = [0 : i32, 0 : i32, 0 : i32, 0 : i32], ends = [1 : i32, 2 : i32, 4 : i32, 4 : i32], step = [1 : i32, 1 : i32, 1 : i32, 1 : i32]}> : (tensor<1x2x4x8xf32>) -> tensor<1x2x4x4xf32>
    %hi = "ttir.slice_static"(%x) <{begins = [0 : i32, 0 : i32, 0 : i32, 4 : i32], ends = [1 : i32, 2 : i32, 4 : i32, 8 : i32], step = [1 : i32, 1 : i32, 1 : i32, 1 : i32]}> : (tensor<1x2x4x8xf32>) -> tensor<1x2x4x4xf32>
    %neg_hi = "ttir.neg"(%hi) : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %rotated = "ttir.concat"(%neg_hi, %lo) <{dim = 3 : si32}> : (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>) -> tensor<1x2x4x8xf32>

    %x_cos = "ttir.multiply"(%x, %cos) : (tensor<1x2x4x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x4x8xf32>
    %rot_sin = "ttir.multiply"(%rotated, %sin) : (tensor<1x2x4x8xf32>, tensor<1x1x4x8xf32>) -> tensor<1x2x4x8xf32>
    %result = "ttir.add"(%x_cos, %rot_sin) : (tensor<1x2x4x8xf32>, tensor<1x2x4x8xf32>) -> tensor<1x2x4x8xf32>
    return %result : tensor<1x2x4x8xf32>
  }
}

// =========================================================================
// Pattern 2: complex rotation (expanded) RoPE
// =========================================================================

// Basic expanded RoPE with half-dim cos/sin.
// CHECK-LABEL: @rope_expanded_basic
// CHECK: "ttcore.composite"
// CHECK-SAME: composite_name = "rotary_embedding"
module {
  func.func @rope_expanded_basic(%x: tensor<16x8x1x64xbf16>, %cos_h: tensor<1x1x1x32xbf16>, %sin_h: tensor<1x1x1x32xbf16>) -> tensor<16x8x1x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos_h) <{broadcast_dimensions = array<i64: 16, 8, 1, 1>}> : (tensor<1x1x1x32xbf16>) -> tensor<16x8x1x32xbf16>
    %sin_bc = "ttir.broadcast"(%sin_h) <{broadcast_dimensions = array<i64: 16, 8, 1, 1>}> : (tensor<1x1x1x32xbf16>) -> tensor<16x8x1x32xbf16>

    %first = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [16:i32, 8:i32, 1:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<16x8x1x64xbf16>) -> tensor<16x8x1x32xbf16>
    %second = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [16:i32, 8:i32, 1:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<16x8x1x64xbf16>) -> tensor<16x8x1x32xbf16>

    %fc = "ttir.multiply"(%first, %cos_bc) : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x32xbf16>
    %ss = "ttir.multiply"(%second, %sin_bc) : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x32xbf16>
    %sub = "ttir.subtract"(%fc, %ss) : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x32xbf16>

    %sc = "ttir.multiply"(%second, %cos_bc) : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x32xbf16>
    %fs = "ttir.multiply"(%first, %sin_bc) : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x32xbf16>
    %add = "ttir.add"(%sc, %fs) : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x32xbf16>

    %result = "ttir.concat"(%sub, %add) <{dim = 3 : si32}> : (tensor<16x8x1x32xbf16>, tensor<16x8x1x32xbf16>) -> tensor<16x8x1x64xbf16>
    return %result : tensor<16x8x1x64xbf16>
  }
}

// =========================================================================
// Negative tests
// =========================================================================

// Both halves negated — not valid rotate_half.
// CHECK-LABEL: @rope_neg_both_halves_no_fuse
// CHECK-NOT: "ttcore.composite"
// CHECK: "ttir.add"
module {
  func.func @rope_neg_both_halves_no_fuse(%x: tensor<1x8x1x64xbf16>, %cos: tensor<1x1x1x64xbf16>, %sin: tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos) <{broadcast_dimensions = array<i64: 1, 8, 1, 1>}> : (tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %x_cos = "ttir.multiply"(%x, %cos_bc) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>

    %x_hi = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [1:i32, 8:i32, 1:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x1x64xbf16>) -> tensor<1x8x1x32xbf16>
    %neg_hi = "ttir.neg"(%x_hi) : (tensor<1x8x1x32xbf16>) -> tensor<1x8x1x32xbf16>
    %x_lo = "ttir.slice_static"(%x) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 8:i32, 1:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x1x64xbf16>) -> tensor<1x8x1x32xbf16>
    %neg_lo = "ttir.neg"(%x_lo) : (tensor<1x8x1x32xbf16>) -> tensor<1x8x1x32xbf16>
    %rotated = "ttir.concat"(%neg_hi, %neg_lo) <{dim = 3 : si32}> : (tensor<1x8x1x32xbf16>, tensor<1x8x1x32xbf16>) -> tensor<1x8x1x64xbf16>

    %sin_bc = "ttir.broadcast"(%sin) <{broadcast_dimensions = array<i64: 1, 8, 1, 1>}> : (tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %rot_sin = "ttir.multiply"(%rotated, %sin_bc) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %result = "ttir.add"(%x_cos, %rot_sin) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    return %result : tensor<1x8x1x64xbf16>
  }
}

// Different x sources: cos branch uses %x, sin branch uses %y.
// CHECK-LABEL: @rope_different_x_sources_no_fuse
// CHECK-NOT: "ttcore.composite"
// CHECK: "ttir.add"
module {
  func.func @rope_different_x_sources_no_fuse(%x: tensor<1x8x1x64xbf16>, %y: tensor<1x8x1x64xbf16>, %cos: tensor<1x1x1x64xbf16>, %sin: tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos) <{broadcast_dimensions = array<i64: 1, 8, 1, 1>}> : (tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %x_cos = "ttir.multiply"(%x, %cos_bc) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>

    %y_hi = "ttir.slice_static"(%y) <{begins = [0:i32, 0:i32, 0:i32, 32:i32], ends = [1:i32, 8:i32, 1:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x1x64xbf16>) -> tensor<1x8x1x32xbf16>
    %neg_hi = "ttir.neg"(%y_hi) : (tensor<1x8x1x32xbf16>) -> tensor<1x8x1x32xbf16>
    %y_lo = "ttir.slice_static"(%y) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 8:i32, 1:i32, 32:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x1x64xbf16>) -> tensor<1x8x1x32xbf16>
    %rotated = "ttir.concat"(%neg_hi, %y_lo) <{dim = 3 : si32}> : (tensor<1x8x1x32xbf16>, tensor<1x8x1x32xbf16>) -> tensor<1x8x1x64xbf16>

    %sin_bc = "ttir.broadcast"(%sin) <{broadcast_dimensions = array<i64: 1, 8, 1, 1>}> : (tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %rot_sin = "ttir.multiply"(%rotated, %sin_bc) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %result = "ttir.add"(%x_cos, %rot_sin) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    return %result : tensor<1x8x1x64xbf16>
  }
}

// No rotate_half: sin branch multiplies x directly.
// CHECK-LABEL: @rope_no_rotate_half_no_fuse
// CHECK-NOT: "ttcore.composite"
// CHECK: "ttir.add"
module {
  func.func @rope_no_rotate_half_no_fuse(%x: tensor<1x8x1x64xbf16>, %cos: tensor<1x1x1x64xbf16>, %sin: tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16> {
    %cos_bc = "ttir.broadcast"(%cos) <{broadcast_dimensions = array<i64: 1, 8, 1, 1>}> : (tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %x_cos = "ttir.multiply"(%x, %cos_bc) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>

    %sin_bc = "ttir.broadcast"(%sin) <{broadcast_dimensions = array<i64: 1, 8, 1, 1>}> : (tensor<1x1x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %x_sin = "ttir.multiply"(%x, %sin_bc) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    %result = "ttir.add"(%x_cos, %x_sin) : (tensor<1x8x1x64xbf16>, tensor<1x8x1x64xbf16>) -> tensor<1x8x1x64xbf16>
    return %result : tensor<1x8x1x64xbf16>
  }
}

// =========================================================================
// Pattern 3: interleaved-pair RoPE
// =========================================================================

// Interleaved-pair RoPE chain at TTIR level. The matcher should fold the
// entire reshape -> slice -> reshape -> broadcast -> multiply -> add ->
// reshape chain into a single ttcore.composite (with surrounding
// permutations for interleaved <-> rotate-half conversion).
// CHECK-LABEL: @rope_interleaved_pair_basic
// CHECK: "ttcore.composite"
// CHECK-SAME: composite_name = "rotary_embedding"
module {
  func.func @rope_interleaved_pair_basic(
      %x: tensor<1x4x2x8xf32>,
      %freqs: tensor<1x4x1x4x2x2xf32>) -> tensor<1x4x2x8xf32> {

    // ---- col 0 of freqs_cis 2x2 = [cos, sin] ----
    %f0_slice = "ttir.slice_static"(%freqs) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32, 1:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x1x4x2x2xf32>) -> tensor<1x4x1x4x2x1xf32>
    %f0_r1 = "ttir.reshape"(%f0_slice) <{shape = [1:i32, 4:i32, 4:i32, 2:i32]}> : (tensor<1x4x1x4x2x1xf32>) -> tensor<1x4x4x2xf32>
    %f0_r2 = "ttir.reshape"(%f0_r1) <{shape = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32]}> : (tensor<1x4x4x2xf32>) -> tensor<1x4x1x4x2xf32>
    %f0_bc = "ttir.broadcast"(%f0_r2) <{broadcast_dimensions = array<i64: 1, 1, 2, 1, 1>}> : (tensor<1x4x1x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    // ---- col 1 of freqs_cis 2x2 = [-sin, cos] ----
    %f1_slice = "ttir.slice_static"(%freqs) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 1:i32], ends = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32, 2:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x1x4x2x2xf32>) -> tensor<1x4x1x4x2x1xf32>
    %f1_r1 = "ttir.reshape"(%f1_slice) <{shape = [1:i32, 4:i32, 4:i32, 2:i32]}> : (tensor<1x4x1x4x2x1xf32>) -> tensor<1x4x4x2xf32>
    %f1_r2 = "ttir.reshape"(%f1_r1) <{shape = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32]}> : (tensor<1x4x4x2xf32>) -> tensor<1x4x1x4x2xf32>
    %f1_bc = "ttir.broadcast"(%f1_r2) <{broadcast_dimensions = array<i64: 1, 1, 2, 1, 1>}> : (tensor<1x4x1x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    // ---- reshape x to expose pairs: (1,4,2,8) -> (1,4,2,4,1,2) ----
    %x_6d = "ttir.reshape"(%x) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 2:i32]}> : (tensor<1x4x2x8xf32>) -> tensor<1x4x2x4x1x2xf32>

    // ---- pair index 0 (real) ----
    %x0_slice = "ttir.slice_static"(%x_6d) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 1:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x2x4x1x2xf32>) -> tensor<1x4x2x4x1x1xf32>
    %x0_r1 = "ttir.reshape"(%x0_slice) <{shape = [1:i32, 4:i32, 2:i32, 4:i32]}> : (tensor<1x4x2x4x1x1xf32>) -> tensor<1x4x2x4xf32>
    %x0_r2 = "ttir.reshape"(%x0_r1) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32]}> : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4x1xf32>
    %x0_bc = "ttir.broadcast"(%x0_r2) <{broadcast_dimensions = array<i64: 1, 1, 1, 1, 2>}> : (tensor<1x4x2x4x1xf32>) -> tensor<1x4x2x4x2xf32>

    // ---- pair index 1 (imag) ----
    %x1_slice = "ttir.slice_static"(%x_6d) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 1:i32], ends = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 2:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x2x4x1x2xf32>) -> tensor<1x4x2x4x1x1xf32>
    %x1_r1 = "ttir.reshape"(%x1_slice) <{shape = [1:i32, 4:i32, 2:i32, 4:i32]}> : (tensor<1x4x2x4x1x1xf32>) -> tensor<1x4x2x4xf32>
    %x1_r2 = "ttir.reshape"(%x1_r1) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32]}> : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4x1xf32>
    %x1_bc = "ttir.broadcast"(%x1_r2) <{broadcast_dimensions = array<i64: 1, 1, 1, 1, 2>}> : (tensor<1x4x2x4x1xf32>) -> tensor<1x4x2x4x2xf32>

    // ---- multiply col0 * x_real + col1 * x_imag ----
    %cos_branch = "ttir.multiply"(%f0_bc, %x0_bc) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>
    %sin_branch = "ttir.multiply"(%f1_bc, %x1_bc) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>
    %sum = "ttir.add"(%cos_branch, %sin_branch) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    // ---- flatten back to 4D ----
    %result = "ttir.reshape"(%sum) <{shape = [1:i32, 4:i32, 2:i32, 8:i32]}> : (tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x8xf32>
    return %result : tensor<1x4x2x8xf32>
  }
}

// Column 1 read as a flat gather over a linearised freqs_cis instead of a
// slice. The gathered column is inferred as the complement of the sliced one.
// CHECK-LABEL: @rope_interleaved_pair_gathered_column
// CHECK: "ttcore.composite"
// CHECK-SAME: composite_name = "rotary_embedding"
module {
  func.func @rope_interleaved_pair_gathered_column(
      %x: tensor<1x4x2x8xf32>,
      %freqs: tensor<1x4x1x4x2x2xf32>,
      %idx: tensor<1x4x1x4x2xi64>,
      %zero: tensor<32xi64>,
      %size: tensor<32xi64>) -> tensor<1x4x2x8xf32> {

    // ---- col 0, sliced ----
    %f0_slice = "ttir.slice_static"(%freqs) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32, 1:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x1x4x2x2xf32>) -> tensor<1x4x1x4x2x1xf32>
    %f0_r1 = "ttir.reshape"(%f0_slice) <{shape = [1:i32, 4:i32, 4:i32, 2:i32]}> : (tensor<1x4x1x4x2x1xf32>) -> tensor<1x4x4x2xf32>
    %f0_r2 = "ttir.reshape"(%f0_r1) <{shape = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32]}> : (tensor<1x4x4x2xf32>) -> tensor<1x4x1x4x2xf32>
    %f0_bc = "ttir.broadcast"(%f0_r2) <{broadcast_dimensions = array<i64: 1, 1, 2, 1, 1>}> : (tensor<1x4x1x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    // ---- col 1, gathered ----
    %flat = "ttir.reshape"(%freqs) <{shape = [64:i32]}> : (tensor<1x4x1x4x2x2xf32>) -> tensor<64xf32>
    %table = "ttir.reshape"(%flat) <{shape = [64:i32, 1:i32]}> : (tensor<64xf32>) -> tensor<64x1xf32>
    %idx_flat = "ttir.reshape"(%idx) <{shape = [32:i32]}> : (tensor<1x4x1x4x2xi64>) -> tensor<32xi64>
    %ge = "ttir.ge"(%idx_flat, %zero) : (tensor<32xi64>, tensor<32xi64>) -> tensor<32xi1>
    %off = "ttir.add"(%idx_flat, %size) : (tensor<32xi64>, tensor<32xi64>) -> tensor<32xi64>
    %sel = "ttir.where"(%ge, %idx_flat, %off) : (tensor<32xi1>, tensor<32xi64>, tensor<32xi64>) -> tensor<32xi64>
    %idx_u = "ttir.typecast"(%sel) : (tensor<32xi64>) -> tensor<32xui32>
    %idx_2d = "ttir.reshape"(%idx_u) <{shape = [1:i32, 32:i32]}> : (tensor<32xui32>) -> tensor<1x32xui32>
    %emb = "ttir.embedding"(%idx_2d, %table) : (tensor<1x32xui32>, tensor<64x1xf32>) -> tensor<1x32x1xf32>
    %e_flat = "ttir.reshape"(%emb) <{shape = [32:i32]}> : (tensor<1x32x1xf32>) -> tensor<32xf32>
    %f1_r1 = "ttir.reshape"(%e_flat) <{shape = [1:i32, 4:i32, 4:i32, 2:i32]}> : (tensor<32xf32>) -> tensor<1x4x4x2xf32>
    %f1_r2 = "ttir.reshape"(%f1_r1) <{shape = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32]}> : (tensor<1x4x4x2xf32>) -> tensor<1x4x1x4x2xf32>
    %f1_bc = "ttir.broadcast"(%f1_r2) <{broadcast_dimensions = array<i64: 1, 1, 2, 1, 1>}> : (tensor<1x4x1x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    %x_6d = "ttir.reshape"(%x) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 2:i32]}> : (tensor<1x4x2x8xf32>) -> tensor<1x4x2x4x1x2xf32>

    %x0_slice = "ttir.slice_static"(%x_6d) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 1:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x2x4x1x2xf32>) -> tensor<1x4x2x4x1x1xf32>
    %x0_r1 = "ttir.reshape"(%x0_slice) <{shape = [1:i32, 4:i32, 2:i32, 4:i32]}> : (tensor<1x4x2x4x1x1xf32>) -> tensor<1x4x2x4xf32>
    %x0_r2 = "ttir.reshape"(%x0_r1) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32]}> : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4x1xf32>
    %x0_bc = "ttir.broadcast"(%x0_r2) <{broadcast_dimensions = array<i64: 1, 1, 1, 1, 2>}> : (tensor<1x4x2x4x1xf32>) -> tensor<1x4x2x4x2xf32>

    %x1_slice = "ttir.slice_static"(%x_6d) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 1:i32], ends = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 2:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x2x4x1x2xf32>) -> tensor<1x4x2x4x1x1xf32>
    %x1_r1 = "ttir.reshape"(%x1_slice) <{shape = [1:i32, 4:i32, 2:i32, 4:i32]}> : (tensor<1x4x2x4x1x1xf32>) -> tensor<1x4x2x4xf32>
    %x1_r2 = "ttir.reshape"(%x1_r1) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32]}> : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4x1xf32>
    %x1_bc = "ttir.broadcast"(%x1_r2) <{broadcast_dimensions = array<i64: 1, 1, 1, 1, 2>}> : (tensor<1x4x2x4x1xf32>) -> tensor<1x4x2x4x2xf32>

    %cos_branch = "ttir.multiply"(%f0_bc, %x0_bc) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>
    %sin_branch = "ttir.multiply"(%f1_bc, %x1_bc) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>
    %sum = "ttir.add"(%cos_branch, %sin_branch) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    %result = "ttir.reshape"(%sum) <{shape = [1:i32, 4:i32, 2:i32, 8:i32]}> : (tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x8xf32>
    return %result : tensor<1x4x2x8xf32>
  }
}

// Both columns gathered — neither column is proven, so nothing to infer from.
// CHECK-LABEL: @rope_interleaved_pair_both_gathered_no_fuse
// CHECK-NOT: "ttcore.composite"
// CHECK: "ttir.add"
module {
  func.func @rope_interleaved_pair_both_gathered_no_fuse(
      %x: tensor<1x4x2x8xf32>,
      %freqs: tensor<1x4x1x4x2x2xf32>,
      %idx0: tensor<1x4x1x4x2xi64>,
      %idx1: tensor<1x4x1x4x2xi64>,
      %zero: tensor<32xi64>,
      %size: tensor<32xi64>) -> tensor<1x4x2x8xf32> {

    %flat = "ttir.reshape"(%freqs) <{shape = [64:i32]}> : (tensor<1x4x1x4x2x2xf32>) -> tensor<64xf32>
    %table = "ttir.reshape"(%flat) <{shape = [64:i32, 1:i32]}> : (tensor<64xf32>) -> tensor<64x1xf32>

    %i0_flat = "ttir.reshape"(%idx0) <{shape = [32:i32]}> : (tensor<1x4x1x4x2xi64>) -> tensor<32xi64>
    %ge0 = "ttir.ge"(%i0_flat, %zero) : (tensor<32xi64>, tensor<32xi64>) -> tensor<32xi1>
    %off0 = "ttir.add"(%i0_flat, %size) : (tensor<32xi64>, tensor<32xi64>) -> tensor<32xi64>
    %sel0 = "ttir.where"(%ge0, %i0_flat, %off0) : (tensor<32xi1>, tensor<32xi64>, tensor<32xi64>) -> tensor<32xi64>
    %u0 = "ttir.typecast"(%sel0) : (tensor<32xi64>) -> tensor<32xui32>
    %u0_2d = "ttir.reshape"(%u0) <{shape = [1:i32, 32:i32]}> : (tensor<32xui32>) -> tensor<1x32xui32>
    %emb0 = "ttir.embedding"(%u0_2d, %table) : (tensor<1x32xui32>, tensor<64x1xf32>) -> tensor<1x32x1xf32>
    %e0_r1 = "ttir.reshape"(%emb0) <{shape = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32]}> : (tensor<1x32x1xf32>) -> tensor<1x4x1x4x2xf32>
    %f0_bc = "ttir.broadcast"(%e0_r1) <{broadcast_dimensions = array<i64: 1, 1, 2, 1, 1>}> : (tensor<1x4x1x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    %i1_flat = "ttir.reshape"(%idx1) <{shape = [32:i32]}> : (tensor<1x4x1x4x2xi64>) -> tensor<32xi64>
    %ge1 = "ttir.ge"(%i1_flat, %zero) : (tensor<32xi64>, tensor<32xi64>) -> tensor<32xi1>
    %off1 = "ttir.add"(%i1_flat, %size) : (tensor<32xi64>, tensor<32xi64>) -> tensor<32xi64>
    %sel1 = "ttir.where"(%ge1, %i1_flat, %off1) : (tensor<32xi1>, tensor<32xi64>, tensor<32xi64>) -> tensor<32xi64>
    %u1 = "ttir.typecast"(%sel1) : (tensor<32xi64>) -> tensor<32xui32>
    %u1_2d = "ttir.reshape"(%u1) <{shape = [1:i32, 32:i32]}> : (tensor<32xui32>) -> tensor<1x32xui32>
    %emb1 = "ttir.embedding"(%u1_2d, %table) : (tensor<1x32xui32>, tensor<64x1xf32>) -> tensor<1x32x1xf32>
    %e1_r1 = "ttir.reshape"(%emb1) <{shape = [1:i32, 4:i32, 1:i32, 4:i32, 2:i32]}> : (tensor<1x32x1xf32>) -> tensor<1x4x1x4x2xf32>
    %f1_bc = "ttir.broadcast"(%e1_r1) <{broadcast_dimensions = array<i64: 1, 1, 2, 1, 1>}> : (tensor<1x4x1x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    %x_6d = "ttir.reshape"(%x) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 2:i32]}> : (tensor<1x4x2x8xf32>) -> tensor<1x4x2x4x1x2xf32>

    %x0_slice = "ttir.slice_static"(%x_6d) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 1:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x2x4x1x2xf32>) -> tensor<1x4x2x4x1x1xf32>
    %x0_r1 = "ttir.reshape"(%x0_slice) <{shape = [1:i32, 4:i32, 2:i32, 4:i32]}> : (tensor<1x4x2x4x1x1xf32>) -> tensor<1x4x2x4xf32>
    %x0_r2 = "ttir.reshape"(%x0_r1) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32]}> : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4x1xf32>
    %x0_bc = "ttir.broadcast"(%x0_r2) <{broadcast_dimensions = array<i64: 1, 1, 1, 1, 2>}> : (tensor<1x4x2x4x1xf32>) -> tensor<1x4x2x4x2xf32>

    %x1_slice = "ttir.slice_static"(%x_6d) <{begins = [0:i32, 0:i32, 0:i32, 0:i32, 0:i32, 1:i32], ends = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32, 2:i32], step = [1:i32, 1:i32, 1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x4x2x4x1x2xf32>) -> tensor<1x4x2x4x1x1xf32>
    %x1_r1 = "ttir.reshape"(%x1_slice) <{shape = [1:i32, 4:i32, 2:i32, 4:i32]}> : (tensor<1x4x2x4x1x1xf32>) -> tensor<1x4x2x4xf32>
    %x1_r2 = "ttir.reshape"(%x1_r1) <{shape = [1:i32, 4:i32, 2:i32, 4:i32, 1:i32]}> : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4x1xf32>
    %x1_bc = "ttir.broadcast"(%x1_r2) <{broadcast_dimensions = array<i64: 1, 1, 1, 1, 2>}> : (tensor<1x4x2x4x1xf32>) -> tensor<1x4x2x4x2xf32>

    %cos_branch = "ttir.multiply"(%f0_bc, %x0_bc) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>
    %sin_branch = "ttir.multiply"(%f1_bc, %x1_bc) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>
    %sum = "ttir.add"(%cos_branch, %sin_branch) : (tensor<1x4x2x4x2xf32>, tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x4x2xf32>

    %result = "ttir.reshape"(%sum) <{shape = [1:i32, 4:i32, 2:i32, 8:i32]}> : (tensor<1x4x2x4x2xf32>) -> tensor<1x4x2x8xf32>
    return %result : tensor<1x4x2x8xf32>
  }
}

// =========================================================================
// Pattern 4: backward RoPE
// =========================================================================

// Backward rotate-half emitted as two zero-padded concats. This is the
// transpose rotation:
//   x*cos + concat((x*sin)[D/2:], -(x*sin)[:D/2]).
// CHECK-LABEL: @rope_backward_zero_padded
// CHECK: "ttcore.composite"
// CHECK-SAME: composite_name = "rotary_embedding"
module {
  func.func @rope_backward_zero_padded(%x: tensor<1x8x256x128xbf16>, %cos: tensor<1x1x256x128xbf16>, %sin: tensor<1x1x256x128xbf16>) -> tensor<1x8x256x128xbf16> {
    %x_sin = "ttir.multiply"(%x, %sin) : (tensor<1x8x256x128xbf16>, tensor<1x1x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    %lo = "ttir.slice_static"(%x_sin) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 8:i32, 256:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x256x128xbf16>) -> tensor<1x8x256x64xbf16>
    %hi = "ttir.slice_static"(%x_sin) <{begins = [0:i32, 0:i32, 0:i32, 64:i32], ends = [1:i32, 8:i32, 256:i32, 128:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x256x128xbf16>) -> tensor<1x8x256x64xbf16>
    %neg_lo = "ttir.neg"(%lo) : (tensor<1x8x256x64xbf16>) -> tensor<1x8x256x64xbf16>

    %zeros0 = "ttir.zeros"() <{shape = array<i32: 1, 8, 256, 128>}> : () -> tensor<1x8x256x128xbf16>
    %neg_lo_bc = "ttir.broadcast"(%neg_lo) <{broadcast_dimensions = array<i64: 1, 1, 1, 1>}> : (tensor<1x8x256x64xbf16>) -> tensor<1x8x256x64xbf16>
    %zero_lo = "ttir.slice_static"(%zeros0) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 8:i32, 256:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x256x128xbf16>) -> tensor<1x8x256x64xbf16>
    %low_padded = "ttir.concat"(%zero_lo, %neg_lo_bc) <{dim = 3 : si32}> : (tensor<1x8x256x64xbf16>, tensor<1x8x256x64xbf16>) -> tensor<1x8x256x128xbf16>

    %zeros1 = "ttir.zeros"() <{shape = array<i32: 1, 8, 256, 128>}> : () -> tensor<1x8x256x128xbf16>
    %hi_bc = "ttir.broadcast"(%hi) <{broadcast_dimensions = array<i64: 1, 1, 1, 1>}> : (tensor<1x8x256x64xbf16>) -> tensor<1x8x256x64xbf16>
    %zero_hi = "ttir.slice_static"(%zeros1) <{begins = [0:i32, 0:i32, 0:i32, 64:i32], ends = [1:i32, 8:i32, 256:i32, 128:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x256x128xbf16>) -> tensor<1x8x256x64xbf16>
    %high_padded = "ttir.concat"(%hi_bc, %zero_hi) <{dim = 3 : si32}> : (tensor<1x8x256x64xbf16>, tensor<1x8x256x64xbf16>) -> tensor<1x8x256x128xbf16>

    %rotated = "ttir.add"(%low_padded, %high_padded) : (tensor<1x8x256x128xbf16>, tensor<1x8x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    %x_cos = "ttir.multiply"(%x, %cos) : (tensor<1x8x256x128xbf16>, tensor<1x1x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    %result = "ttir.add"(%rotated, %x_cos) : (tensor<1x8x256x128xbf16>, tensor<1x8x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    return %result : tensor<1x8x256x128xbf16>
  }
}

// A visibly duplicated sine cache only needs a full-width negation; swapping
// its identical halves would be redundant.
// CHECK-LABEL: @rope_backward_self_concat_sin
// CHECK: %[[SIN:.*]] = "ttir.concat"(%arg2, %arg2)
// CHECK-NOT: "ttir.slice_static"(%[[SIN]])
// CHECK: %[[NEG_SIN:.*]] = "ttir.neg"(%[[SIN]])
// CHECK: "ttcore.composite"(%arg0, %arg1, %[[NEG_SIN]])
// CHECK-SAME: composite_name = "rotary_embedding"
module {
  func.func @rope_backward_self_concat_sin(%x: tensor<1x8x256x128xbf16>, %cos: tensor<1x1x256x128xbf16>, %sin_h: tensor<1x1x256x64xbf16>) -> tensor<1x8x256x128xbf16> {
    %sin = "ttir.concat"(%sin_h, %sin_h) <{dim = 3 : si32}> : (tensor<1x1x256x64xbf16>, tensor<1x1x256x64xbf16>) -> tensor<1x1x256x128xbf16>
    %x_sin = "ttir.multiply"(%x, %sin) : (tensor<1x8x256x128xbf16>, tensor<1x1x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    %lo = "ttir.slice_static"(%x_sin) <{begins = [0:i32, 0:i32, 0:i32, 0:i32], ends = [1:i32, 8:i32, 256:i32, 64:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x256x128xbf16>) -> tensor<1x8x256x64xbf16>
    %hi = "ttir.slice_static"(%x_sin) <{begins = [0:i32, 0:i32, 0:i32, 64:i32], ends = [1:i32, 8:i32, 256:i32, 128:i32], step = [1:i32, 1:i32, 1:i32, 1:i32]}> : (tensor<1x8x256x128xbf16>) -> tensor<1x8x256x64xbf16>
    %neg_lo = "ttir.neg"(%lo) : (tensor<1x8x256x64xbf16>) -> tensor<1x8x256x64xbf16>
    %zero = "ttir.zeros"() <{shape = array<i32: 1, 8, 256, 64>}> : () -> tensor<1x8x256x64xbf16>
    %low_padded = "ttir.concat"(%zero, %neg_lo) <{dim = 3 : si32}> : (tensor<1x8x256x64xbf16>, tensor<1x8x256x64xbf16>) -> tensor<1x8x256x128xbf16>
    %high_padded = "ttir.concat"(%hi, %zero) <{dim = 3 : si32}> : (tensor<1x8x256x64xbf16>, tensor<1x8x256x64xbf16>) -> tensor<1x8x256x128xbf16>
    %rotated = "ttir.add"(%low_padded, %high_padded) : (tensor<1x8x256x128xbf16>, tensor<1x8x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    %x_cos = "ttir.multiply"(%x, %cos) : (tensor<1x8x256x128xbf16>, tensor<1x1x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    %result = "ttir.add"(%rotated, %x_cos) : (tensor<1x8x256x128xbf16>, tensor<1x8x256x128xbf16>) -> tensor<1x8x256x128xbf16>
    return %result : tensor<1x8x256x128xbf16>
  }
}
