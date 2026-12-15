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

#include "jaxlib/mlir/_mlir_libs/canonical_private_functions.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

namespace jax {
namespace {

using References = llvm::SmallVector<mlir::StringAttr>;

// The private functions `from` (its attributes and the operations in it) uses,
// each once, in the order of its uses; nullopt where an operation in it may
// hold uses no walk sees.
std::optional<References> PrivateReferences(
    mlir::Operation* from, const llvm::DenseSet<mlir::StringAttr>& privates) {
  std::optional<mlir::SymbolTable::UseRange> uses =
      mlir::SymbolTable::getSymbolUses(from);
  if (!uses) {
    return std::nullopt;
  }
  llvm::SetVector<mlir::StringAttr> references;
  for (const mlir::SymbolTable::SymbolUse& use : *uses) {
    mlir::StringAttr root = use.getSymbolRef().getRootReference();
    if (privates.contains(root)) {
      references.insert(root);
    }
  }
  return References(references.takeVector());
}

// Renames each reference to a key of `names` to its value, in `op`'s
// attributes and in those of the operations in its scope: of a symbol table,
// `op` or one in it, its attributes alone, as its operations name its own
// symbols. (SymbolTable::replaceAllSymbolUses from an operation renames in its
// regions alone, not in its own attributes.)
void RenameReferences(
    mlir::Operation* op,
    const llvm::DenseMap<mlir::StringAttr, mlir::StringAttr>& names) {
  // A reference's nested parts name symbols of the tables its root names, not
  // the module's: each reference is renamed by its root alone, its parts kept.
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](mlir::SymbolRefAttr reference)
          -> std::optional<std::pair<mlir::Attribute, mlir::WalkResult>> {
        auto it = names.find(reference.getRootReference());
        mlir::Attribute renamed =
            it == names.end()
                ? mlir::Attribute(reference)
                : mlir::SymbolRefAttr::get(it->second,
                                           reference.getNestedReferences());
        return std::make_pair(renamed, mlir::WalkResult::skip());
      });
  op->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* inner) {
    replacer.replaceElementsIn(inner, /*replaceAttrs=*/true,
                               /*replaceLocs=*/false, /*replaceTypes=*/false);
    return inner->hasTrait<mlir::OpTrait::SymbolTable>()
               ? mlir::WalkResult::skip()
               : mlir::WalkResult::advance();
  });
}

class CanonicalPrivateFunctionsPass
    : public mlir::PassWrapper<CanonicalPrivateFunctionsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CanonicalPrivateFunctionsPass)

  llvm::StringRef getArgument() const override {
    return "jax-canonical-private-functions";
  }
  llvm::StringRef getDescription() const override {
    return "Names a module's private functions by their place in its call "
           "graph and keeps one of each alike set.";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext* context = module.getContext();

    llvm::MapVector<mlir::StringAttr, mlir::func::FuncOp> privates;
    References names;
    llvm::SmallVector<mlir::Operation*> roots;
    for (mlir::Operation& op : *module.getBody()) {
      if (auto name = op.getAttrOfType<mlir::StringAttr>(
              mlir::SymbolTable::getSymbolAttrName())) {
        names.push_back(name);
      }
      auto function = mlir::dyn_cast<mlir::func::FuncOp>(op);
      if (function && function.isPrivate() && !function.isDeclaration()) {
        privates.insert({function.getSymNameAttr(), function});
      } else {
        roots.push_back(&op);
      }
    }
    if (privates.empty()) {
      return;
    }
    llvm::DenseSet<mlir::StringAttr> private_names;
    for (const auto& [name, function] : privates) {
      private_names.insert(name);
    }

    llvm::DenseMap<mlir::StringAttr, References> callees;
    for (const auto& [name, function] : privates) {
      std::optional<References> references =
          PrivateReferences(function, private_names);
      if (!references) {
        return;
      }
      callees[name] = std::move(*references);
    }
    llvm::SmallVector<std::pair<mlir::Operation*, References>> root_references;
    for (mlir::Operation* root : roots) {
      std::optional<References> references =
          PrivateReferences(root, private_names);
      if (!references) {
        return;
      }
      root_references.emplace_back(root, std::move(*references));
    }

    // The post order of the private functions from the roots' references.
    References order;
    llvm::DenseSet<mlir::StringAttr> entered;
    for (const auto& [root, references] : root_references) {
      for (mlir::StringAttr reference : references) {
        if (!entered.insert(reference).second) {
          continue;
        }
        llvm::SmallVector<std::pair<mlir::StringAttr, size_t>> stack = {
            {reference, 0}};
        while (!stack.empty()) {
          auto [name, next] = stack.back();
          const References& pending = callees.find(name)->second;
          if (next < pending.size()) {
            ++stack.back().second;
            if (entered.insert(pending[next]).second) {
              stack.push_back({pending[next], 0});
            }
            continue;
          }
          stack.pop_back();
          order.push_back(name);
        }
      }
    }

    // The names that stay: every symbol of the module but the private
    // functions named here, alike in every process of a program.
    llvm::DenseSet<mlir::StringAttr> named(order.begin(), order.end());
    llvm::DenseSet<mlir::StringAttr> staying;
    for (mlir::StringAttr name : names) {
      if (!named.contains(name)) {
        staying.insert(name);
      }
    }
    // The functions named here are first named by temporary names no symbol
    // of the module starts with, so no reference is renamed to a name another
    // still holds.
    std::string temporary = "canonical.";
    while (llvm::any_of(names, [&](mlir::StringAttr name) {
      return name.getValue().starts_with(temporary);
    })) {
      temporary += "_";
    }

    llvm::DenseMap<mlir::StringAttr, mlir::StringAttr> renamed;

    llvm::StringMap<mlir::StringAttr> firsts;
    llvm::SmallVector<mlir::func::FuncOp> survivors;
    for (mlir::StringAttr name : order) {
      mlir::func::FuncOp function = privates.lookup(name);
      RenameReferences(function, renamed);
      function.setSymName("");
      std::string printing;
      llvm::raw_string_ostream stream(printing);
      function->print(stream,
                      mlir::OpPrintingFlags().useLocalScope().assumeVerified());
      std::array<uint8_t, 32> digest =
          llvm::SHA256::hash(llvm::arrayRefFromStringRef(printing));
      auto [first, inserted] = firsts.try_emplace(
          llvm::StringRef(reinterpret_cast<const char*>(digest.data()),
                          digest.size()));
      if (inserted) {
        first->second = mlir::StringAttr::get(
            context, temporary + std::to_string(firsts.size() - 1));
        function.setSymNameAttr(first->second);
        survivors.push_back(function);
      } else {
        function.erase();
      }
      renamed[name] = first->second;
    }
    for (const auto& root_reference : root_references) {
      RenameReferences(root_reference.first, renamed);
    }

    // Each surviving function's final name, private.<n> by its order (a name
    // no symbol that stays has), its references renamed to it from the
    // temporary one, and the functions defined in that order after every
    // other operation.
    llvm::DenseMap<mlir::StringAttr, mlir::StringAttr> final_names;
    for (size_t n = 0; n < survivors.size(); ++n) {
      std::string final_name = "private." + std::to_string(n);
      while (staying.contains(mlir::StringAttr::get(context, final_name))) {
        final_name += "_";
      }
      final_names[survivors[n].getSymNameAttr()] =
          mlir::StringAttr::get(context, final_name);
    }
    for (mlir::func::FuncOp function : survivors) {
      RenameReferences(function, final_names);
      function.setSymNameAttr(final_names.lookup(function.getSymNameAttr()));
    }
    for (const auto& root_reference : root_references) {
      RenameReferences(root_reference.first, final_names);
    }
    for (mlir::func::FuncOp function : survivors) {
      function->moveBefore(module.getBody(), module.getBody()->end());
    }
  }
};

}  // namespace

void RegisterCanonicalPrivateFunctionsPass() {
  mlir::PassRegistration<CanonicalPrivateFunctionsPass>();
}

}  // namespace jax
