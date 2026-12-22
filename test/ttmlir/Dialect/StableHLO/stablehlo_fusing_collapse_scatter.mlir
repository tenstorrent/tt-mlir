// REQUIRES: stablehlo
// RUN: ttmlir-opt --stablehlo-fusing -o %t %s
// RUN: FileCheck %s --input-file=%t

module @collapse_row_scatter {
  // index = concat(row, column iota via broadcast_in_dim) -> collapse to a
  // single-axis scatter (dims=[0], column as update window).
  func.func @disguised_row_scatter(%operand: tensor<4x8xbf16>,
                                   %rows: tensor<2x8x1xi64>,
                                   %update: tensor<2x8xbf16>) -> tensor<4x8xbf16> {
    %iota = stablehlo.iota dim = 0 : tensor<8xi64>
    %bcast = stablehlo.broadcast_in_dim %iota, dims = [1]
        : (tensor<8xi64>) -> tensor<2x8x1xi64>
    %idx = stablehlo.concatenate %rows, %bcast, dim = 2
        : (tensor<2x8x1xi64>, tensor<2x8x1xi64>) -> tensor<2x8x2xi64>
    %r = "stablehlo.scatter"(%operand, %idx, %update) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>}> ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %s = stablehlo.add %a, %b : tensor<bf16>
      stablehlo.return %s : tensor<bf16>
    }) : (tensor<4x8xbf16>, tensor<2x8x2xi64>, tensor<2x8xbf16>) -> tensor<4x8xbf16>
    return %r : tensor<4x8xbf16>
    // CHECK-LABEL: func.func @disguised_row_scatter
    // CHECK: "stablehlo.scatter"
    // CHECK-SAME: update_window_dims = [1]
    // CHECK-SAME: scatter_dims_to_operand_dims = [0]
  }

  // Both index components are real (no iota) -> left unchanged.
  func.func @genuine_2d_scatter(%operand: tensor<4x8xbf16>,
                                %rows: tensor<3x1xi64>,
                                %cols: tensor<3x1xi64>,
                                %update: tensor<3xbf16>) -> tensor<4x8xbf16> {
    %idx = stablehlo.concatenate %rows, %cols, dim = 1
        : (tensor<3x1xi64>, tensor<3x1xi64>) -> tensor<3x2xi64>
    %r = "stablehlo.scatter"(%operand, %idx, %update) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>}> ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %s = stablehlo.add %a, %b : tensor<bf16>
      stablehlo.return %s : tensor<bf16>
    }) : (tensor<4x8xbf16>, tensor<3x2xi64>, tensor<3xbf16>) -> tensor<4x8xbf16>
    return %r : tensor<4x8xbf16>
    // CHECK-LABEL: func.func @genuine_2d_scatter
    // CHECK: scatter_dims_to_operand_dims = [0, 1]
  }

  // The iota varies along the row axis (broadcast dims = [0]), not the column
  // axis, so it is not the identity column map -> left unchanged.
  func.func @row_axis_iota_not_collapsed(%operand: tensor<4x8xbf16>,
                                         %rows: tensor<2x8x1xi64>,
                                         %update: tensor<2x8xbf16>) -> tensor<4x8xbf16> {
    %iota = stablehlo.iota dim = 0 : tensor<2xi64>
    %bcast = stablehlo.broadcast_in_dim %iota, dims = [0]
        : (tensor<2xi64>) -> tensor<2x8x1xi64>
    %idx = stablehlo.concatenate %rows, %bcast, dim = 2
        : (tensor<2x8x1xi64>, tensor<2x8x1xi64>) -> tensor<2x8x2xi64>
    %r = "stablehlo.scatter"(%operand, %idx, %update) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>}> ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %s = stablehlo.add %a, %b : tensor<bf16>
      stablehlo.return %s : tensor<bf16>
    }) : (tensor<4x8xbf16>, tensor<2x8x2xi64>, tensor<2x8xbf16>) -> tensor<4x8xbf16>
    return %r : tensor<4x8xbf16>
    // CHECK-LABEL: func.func @row_axis_iota_not_collapsed
    // CHECK: scatter_dims_to_operand_dims = [0, 1]
  }

  func.func @disguised_3d_scatter(%operand: tensor<48x2048x512xf32>,
                                  %argmax: tensor<48x1x512x1xi64>,
                                  %update: tensor<48x1x512xf32>) -> tensor<48x2048x512xf32> {
    %iota0 = stablehlo.iota dim = 0 : tensor<48xi64>
    %b0 = stablehlo.broadcast_in_dim %iota0, dims = [0]
        : (tensor<48xi64>) -> tensor<48x1x512x1xi64>
    %iota2 = stablehlo.iota dim = 0 : tensor<512xi64>
    %b2 = stablehlo.broadcast_in_dim %iota2, dims = [2]
        : (tensor<512xi64>) -> tensor<48x1x512x1xi64>
    %idx = stablehlo.concatenate %b0, %argmax, %b2, dim = 3
        : (tensor<48x1x512x1xi64>, tensor<48x1x512x1xi64>, tensor<48x1x512x1xi64>) -> tensor<48x1x512x3xi64>
    %r = "stablehlo.scatter"(%operand, %idx, %update) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1, 2], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 3>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      stablehlo.return %b : tensor<f32>
    }) : (tensor<48x2048x512xf32>, tensor<48x1x512x3xi64>, tensor<48x1x512xf32>) -> tensor<48x2048x512xf32>
    return %r : tensor<48x2048x512xf32>
    // CHECK-LABEL: func.func @disguised_3d_scatter
    // CHECK: "stablehlo.scatter"
    // CHECK-SAME: inserted_window_dims = [1]
    // CHECK-SAME: input_batching_dims = [0, 2]
    // CHECK-SAME: scatter_indices_batching_dims = [0, 2]
    // CHECK-SAME: scatter_dims_to_operand_dims = [1]
    // CHECK-SAME: index_vector_dim = 3
  }
}
