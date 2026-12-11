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

#include "jaxlib/mosaic/gpu/kernel_cache.h"

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include "absl/status/statusor.h"

namespace mosaic::gpu {
namespace {

// A kernel that counts the live kernels of its target.
struct Kernel {
  Kernel(std::string target, int* live) : target(std::move(target)), live(live) {
    ++*live;
  }
  ~Kernel() { --*live; }

  std::string target;
  int* live;
};

constexpr KernelHash kHash = {1, 2, 3, 4};

TEST(KernelCacheTest, OneModuleForTwoTargetsIsTwoKernels) {
  KernelCache<Kernel> cache;
  int live = 0, made = 0;
  auto get = [&](const std::string& target) {
    return cache.GetOrCreate(
        {kHash, target}, [&]() -> absl::StatusOr<std::unique_ptr<Kernel>> {
          ++made;
          return std::make_unique<Kernel>(target, &live);
        });
  };
  absl::StatusOr<std::shared_ptr<Kernel>> sm90 = get("9.0a");
  absl::StatusOr<std::shared_ptr<Kernel>> sm100 = get("10.0a");
  ASSERT_TRUE(sm90.ok() && sm100.ok());
  EXPECT_EQ((*sm90)->target, "9.0a");
  EXPECT_EQ((*sm100)->target, "10.0a");
  EXPECT_EQ(*get("9.0a"), *sm90);
  EXPECT_EQ(made, 2);
}

TEST(KernelCacheTest, AKernelACallHoldsOutlivesAClear) {
  KernelCache<Kernel> cache;
  int live = 0;
  std::shared_ptr<Kernel> held = *cache.GetOrCreate(
      {kHash, "9.0a"}, [&]() -> absl::StatusOr<std::unique_ptr<Kernel>> {
        return std::make_unique<Kernel>("9.0a", &live);
      });
  cache.Clear();
  EXPECT_EQ(live, 1);
  EXPECT_EQ(held->target, "9.0a");
  held.reset();
  EXPECT_EQ(live, 0);
}

TEST(KernelCacheTest, AKernelMadeAcrossAClearIsItsCallersAlone) {
  KernelCache<Kernel> cache;
  int live = 0, made = 0;
  auto made_across_a_clear = [&]() -> absl::StatusOr<std::unique_ptr<Kernel>> {
    ++made;
    cache.Clear();
    return std::make_unique<Kernel>("9.0a", &live);
  };
  std::shared_ptr<Kernel> first = *cache.GetOrCreate({kHash, "9.0a"},
                                                     made_across_a_clear);
  std::shared_ptr<Kernel> second = *cache.GetOrCreate(
      {kHash, "9.0a"}, [&]() -> absl::StatusOr<std::unique_ptr<Kernel>> {
        ++made;
        return std::make_unique<Kernel>("9.0a", &live);
      });
  EXPECT_NE(first, second);
  EXPECT_EQ(made, 2);
  first.reset();
  EXPECT_EQ(live, 1);
}

}  // namespace
}  // namespace mosaic::gpu
