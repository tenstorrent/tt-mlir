// RUN: ttmlir-opt --ttcore-register-device --d2m-allocate -o %t %s
// RUN: FileCheck %s --input-file=%t

!memreftype_dram = memref<1x1x8x8x!ttcore.tile<32x32, f32>, #ttcore.shard<1024x1024, 1>, #ttcore.memory_space<dram>>

func.func private @consume(!memreftype_dram, !memreftype_dram, !memreftype_dram)

// CHECK-LABEL: func.func @shared_last_use_dealloc_order
func.func @shared_last_use_dealloc_order() {
  // CHECK: %[[A0:.*]] = memref.alloc() {address = {{[0-9]+}} : i64, alignment = {{[0-9]+}} : i64}
  // CHECK: %[[A1:.*]] = memref.alloc() {address = {{[0-9]+}} : i64, alignment = {{[0-9]+}} : i64}
  // CHECK: %[[A2:.*]] = memref.alloc() {address = {{[0-9]+}} : i64, alignment = {{[0-9]+}} : i64}
  // CHECK: call @consume(%[[A0]], %[[A1]], %[[A2]])
  // CHECK-NEXT: memref.dealloc %[[A2]]
  // CHECK-NEXT: memref.dealloc %[[A1]]
  // CHECK-NEXT: memref.dealloc %[[A0]]
  %a0 = memref.alloc() : !memreftype_dram
  %a1 = memref.alloc() : !memreftype_dram
  %a2 = memref.alloc() : !memreftype_dram
  func.call @consume(%a0, %a1, %a2) : (!memreftype_dram, !memreftype_dram, !memreftype_dram) -> ()
  return
}
