/* Copyright 2026 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "jaxlib/mosaic/gpu/collective_barriers.h"

#include <memory>
#include <tuple>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "xla/mosaic/pass_boilerplate.h"

namespace mosaic::gpu {
namespace {

// The mark utils.COLLECTIVE_BARRIER sets on a collective warpgroup barrier.
constexpr llvm::StringLiteral kCollectiveBarrier =
    "mosaic_gpu.collective_barrier";

// How many operations deep two barrier ids are compared.
constexpr int kSameValueDepth = 8;

constexpr llvm::StringLiteral kPureOps[] = {
    "llvm.mlir.constant", "llvm.mlir.undef", "llvm.mlir.poison",
    "gpu.thread_id",      "gpu.block_dim",   "gpu.block_id",
    "gpu.grid_dim",
};

// Whether `op` touches no memory and synchronizes nothing: a collective
// barrier repeated with only such operations between it and the one before it
// syncs nothing new.
bool IsPure(mlir::Operation* op) {
  if (op->getNumRegions() != 0) {
    return false;
  }
  llvm::StringRef name = op->getName().getStringRef();
  return name.starts_with("arith.") || name.starts_with("index.") ||
         name.starts_with("math.") || llvm::is_contained(kPureOps, name);
}

bool SameAttributes(mlir::Operation* a, mlir::Operation* b) {
  return a->getAttrDictionary() == b->getAttrDictionary();
}

// Whether `a` and `b` hold one value: the same SSA value, or the same result,
// of one type, of alike pure operations of the same values (a barrier's index
// recomputed alike), at most `depth` operations deep, compared without merging
// any operation of the module.
bool SameValue(mlir::Value a, mlir::Value b, int depth) {
  if (a == b) {
    return true;
  }
  auto x_result = mlir::dyn_cast<mlir::OpResult>(a);
  auto y_result = mlir::dyn_cast<mlir::OpResult>(b);
  if (depth == 0 || a.getType() != b.getType() || !x_result || !y_result) {
    return false;
  }
  mlir::Operation* x = x_result.getOwner();
  mlir::Operation* y = y_result.getOwner();
  if (x_result.getResultNumber() != y_result.getResultNumber() ||
      x->getName() != y->getName() || !IsPure(x) || !SameAttributes(x, y) ||
      x->getNumOperands() != y->getNumOperands()) {
    return false;
  }
  return llvm::all_of(
      llvm::zip(x->getOperands(), y->getOperands()), [&](auto operands) {
        return SameValue(std::get<0>(operands), std::get<1>(operands),
                         depth - 1);
      });
}

bool SameBarrier(mlir::Operation* a, mlir::Operation* b) {
  return SameAttributes(a, b) && a->getNumOperands() == b->getNumOperands() &&
         llvm::all_of(llvm::zip(a->getOperands(), b->getOperands()),
                      [](auto operands) {
                        return SameValue(std::get<0>(operands),
                                         std::get<1>(operands),
                                         kSameValueDepth);
                      });
}

// Gathers the collective barriers in `op`'s regions (`marked`) and those
// repeating the one before them in their block (`dropped`).
void Walk(mlir::Operation* op, std::vector<mlir::Operation*>& marked,
          std::vector<mlir::Operation*>& dropped) {
  for (mlir::Region& region : op->getRegions()) {
    for (mlir::Block& block : region) {
      // The block's last collective barrier still in force.
      mlir::Operation* last = nullptr;
      for (mlir::Operation& inner : block) {
        if (inner.getName().getStringRef() == "nvvm.barrier" &&
            inner.hasAttr(kCollectiveBarrier)) {
          marked.push_back(&inner);
          if (last != nullptr && SameBarrier(&inner, last)) {
            dropped.push_back(&inner);
          } else {
            last = &inner;
          }
          continue;
        }
        if (!IsPure(&inner)) {
          last = nullptr;
        }
        Walk(&inner, marked, dropped);
      }
    }
  }
}

class DropRepeatedCollectiveBarriersPass
    : public jaxlib::mlir::Pass<DropRepeatedCollectiveBarriersPass,
                                mlir::ModuleOp> {
 public:
  using jaxlib::mlir::Pass<DropRepeatedCollectiveBarriersPass,
                           mlir::ModuleOp>::Pass;
  static constexpr llvm::StringLiteral kArgumentName =
      "mosaic-gpu-drop-repeated-collective-barriers";
  static constexpr llvm::StringLiteral kPassName =
      "DropRepeatedCollectiveBarriersPass";

  void runOnOperation() override {
    std::vector<mlir::Operation*> marked;
    std::vector<mlir::Operation*> dropped;
    Walk(getOperation(), marked, dropped);
    for (mlir::Operation* op : marked) {
      op->removeAttr(kCollectiveBarrier);
    }
    for (mlir::Operation* op : dropped) {
      op->erase();
    }
  }
};

}  // namespace

void registerDropRepeatedCollectiveBarriersPass() {
  ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
    return std::make_unique<DropRepeatedCollectiveBarriersPass>();
  });
}

}  // namespace mosaic::gpu
