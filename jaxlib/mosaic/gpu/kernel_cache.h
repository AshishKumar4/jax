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

#ifndef JAXLIB_MOSAIC_GPU_KERNEL_CACHE_H_
#define JAXLIB_MOSAIC_GPU_KERNEL_CACHE_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"

namespace mosaic::gpu {

using KernelHash = std::array<uint64_t, 4>;

// What a compiled kernel is keyed by: its module's hash and what it was
// compiled for (the GPU's compute capability and the host's target machine,
// or, for one read back from a serialized executable, a fingerprint of the
// kernel it holds). One module compiled for two targets is two kernels.
struct KernelKey {
  KernelHash hash;
  std::string target;

  template <typename H>
  friend H AbslHashValue(H h, const KernelKey& key) {
    return H::combine(std::move(h), key.hash, key.target);
  }
  friend bool operator==(const KernelKey&, const KernelKey&) = default;
};

// A process's compiled kernels, each shared by the calls holding it: a kernel
// a call holds outlives a `Clear`, and a compile begun before a `Clear` hands
// its kernel to its own caller alone.
template <typename Kernel>
class KernelCache {
 public:
  using Factory = absl::FunctionRef<absl::StatusOr<std::unique_ptr<Kernel>>()>;

  // The kernel keyed `key`, made by `factory` where none is held. A thread
  // asking for a kernel another thread is making waits for it rather than
  // making it again: XLA instantiates a program's calls together, and a
  // program calls one kernel from many places (each layer of a model).
  absl::StatusOr<std::shared_ptr<Kernel>> GetOrCreate(const KernelKey& key,
                                                      Factory factory) {
    uint64_t generation;
    {
      absl::MutexLock lock(mutex_);
      std::pair<KernelCache*, const KernelKey*> asked(this, &key);
      mutex_.Await(absl::Condition(
          +[](std::pair<KernelCache*, const KernelKey*>* asked)
              ABSL_EXCLUSIVE_LOCKS_REQUIRED(asked->first->mutex_) {
                return !asked->first->making_.contains(*asked->second);
              },
          &asked));
      if (auto it = kernels_.find(key); it != kernels_.end()) {
        return it->second;
      }
      making_.insert(key);
      generation = generation_;
    }
    // The lock released while it is made, so other kernels are made beside it.
    absl::StatusOr<std::unique_ptr<Kernel>> made = factory();
    absl::MutexLock lock(mutex_);
    making_.erase(key);
    if (!made.ok()) {
      return made.status();
    }
    std::shared_ptr<Kernel> kernel = *std::move(made);
    if (generation != generation_) {
      return kernel;
    }
    return kernels_.try_emplace(key, std::move(kernel)).first->second;
  }

  // Drops every kernel held, each destroyed once no call holds it.
  void Clear() {
    absl::flat_hash_map<KernelKey, std::shared_ptr<Kernel>> cleared;
    absl::MutexLock lock(mutex_);
    cleared.swap(kernels_);
    ++generation_;
  }

 private:
  absl::Mutex mutex_;
  absl::flat_hash_map<KernelKey, std::shared_ptr<Kernel>> kernels_
      ABSL_GUARDED_BY(mutex_);
  // The kernels a thread is making.
  absl::flat_hash_set<KernelKey> making_ ABSL_GUARDED_BY(mutex_);
  // How many times the cache was cleared.
  uint64_t generation_ ABSL_GUARDED_BY(mutex_) = 0;
};

}  // namespace mosaic::gpu

#endif  // JAXLIB_MOSAIC_GPU_KERNEL_CACHE_H_
