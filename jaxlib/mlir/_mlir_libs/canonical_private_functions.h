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

#ifndef JAXLIB_MLIR_MLIR_LIBS_CANONICAL_PRIVATE_FUNCTIONS_H_
#define JAXLIB_MLIR_MLIR_LIBS_CANONICAL_PRIVATE_FUNCTIONS_H_

namespace jax {

// Registers jax-canonical-private-functions, which names a module's private
// functions by their place in its call graph and keeps one of each alike set,
// so that a program states its private functions alike whatever its lowering
// did: a nested jit lowers once per jaxpr traced, so a process that traced one
// again states two alike functions where another states one, each process
// numbering them in the order it made them. A program's cache digests read the
// module it leaves (jax._src.cache_key._canonical).
//
// Each private function with a body, in the post order of the call graph from
// the module's other operations (its public functions, in order), has its
// references renamed to its callees' new names and is printed without its own
// name. The first of each printing survives and each later one is erased, its
// references renamed to the first's. The survivors are named `private.<n>` in
// that order, n counting them, with no name a symbol that stays has (a public
// function's, a declaration's), whatever names the functions had, through
// temporary names no symbol had; and they are defined in that order, after
// every other operation of the module. A declaration keeps its name,
// which links it. A function's references are its symbol uses
// (SymbolTable::getSymbolUses), in any attribute; a module holding an
// operation whose uses no walk sees is left as it is. A symbol table nested in
// the module is a scope of its own: its operations' references name its
// symbols, and are left as they are, while its own attributes' name the
// module's.
void RegisterCanonicalPrivateFunctionsPass();

}  // namespace jax

#endif  // JAXLIB_MLIR_MLIR_LIBS_CANONICAL_PRIVATE_FUNCTIONS_H_
