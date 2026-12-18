// REQUIRES: stablehlo
// RUN: ttmlir-opt --stablehlo-to-ttir-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t
module @jit_batch_norm attributes {} {
  func.func public @test_batch_norm(%arg0: tensor<2x2x2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %result, %batch_mean, %batch_variance = "stablehlo.batch_norm_training"(%arg0, %arg1, %arg2) {
      epsilon = 0.0 : f32,
      feature_index = 1 : i64
    } : (tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>) -> (tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>)
    // CHECK: [[VAL0:%[0-9]+]] = "ttir.zeros"() <{shape = array<i32: 2>}> : () -> tensor<2xf32>
    // CHECK: [[VAL1:%[0-9]+]] = "ttir.ones"() <{shape = array<i32: 2>}> : () -> tensor<2xf32>
    // CHECK: [[RESULT:%[a-z_]+]], [[MEAN:%[a-z_]+]], [[VAR:%[a-z_]+]] = "ttir.batch_norm_training"(%arg0, %arg1, %arg2, [[VAL0]], [[VAL1]]) <{dimension = 1 : i32, epsilon = 0.000000e+00 : f32, momentum = 1.000000e+00 : f32}> : (tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> (tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>)
    // CHECK: [[SCALE:%[0-9]+]] = "ttir.constant"() <{value = dense<8.750000e-01> : tensor<2xf32>}> : () -> tensor<2xf32>
    // CHECK: [[BIASED_VAR:%[0-9]+]] = "ttir.multiply"([[VAR]], [[SCALE]]) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    return %result, %batch_mean, %batch_variance : tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>
    // CHECK: return [[RESULT]], [[MEAN]], [[BIASED_VAR]] : tensor<2x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>
  }

  func.func public @test_batch_norm_single_element(%arg0: tensor<1x2x1x1xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<1x2x1x1xf32>, tensor<2xf32>, tensor<2xf32>) {
    // CHECK-LABEL: func.func public @test_batch_norm_single_element
    %result, %batch_mean, %batch_variance = "stablehlo.batch_norm_training"(%arg0, %arg1, %arg2) {
      epsilon = 0.0 : f32,
      feature_index = 1 : i64
    } : (tensor<1x2x1x1xf32>, tensor<2xf32>, tensor<2xf32>) -> (tensor<1x2x1x1xf32>, tensor<2xf32>, tensor<2xf32>)
    // CHECK: [[RESULT:%[a-z_]+]], [[MEAN:%[a-z_]+]], [[VAR:%[a-z_]+]] = "ttir.batch_norm_training"(%arg0, %arg1, %arg2, %{{[0-9]+}}, %{{[0-9]+}})
    // CHECK: [[ZERO_VAR:%[0-9]+]] = "ttir.zeros"() <{shape = array<i32: 2>}> : () -> tensor<2xf32>
    return %result, %batch_mean, %batch_variance : tensor<1x2x1x1xf32>, tensor<2xf32>, tensor<2xf32>
    // CHECK: return [[RESULT]], [[MEAN]], [[ZERO_VAR]] : tensor<1x2x1x1xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
