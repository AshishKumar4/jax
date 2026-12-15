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

#ifndef JAXLIB_MOSAIC_GPU_COLLECTIVE_BARRIERS_H_
#define JAXLIB_MOSAIC_GPU_COLLECTIVE_BARRIERS_H_

namespace mosaic::gpu {

// Registers mosaic-gpu-drop-repeated-collective-barriers: drops each collective
// warpgroup barrier (an nvvm.barrier marked mosaic_gpu.collective_barrier)
// that repeats one before it in its block, of the same operands and
// attributes, with only pure operations between; then removes every mark.
// Both barriers are reached by every thread of the warpgroup from the same
// program point, so the second syncs nothing the first did not. Barrier ids
// recomputed alike, by alike pure operations of alike values, are one. No
// operation but a dropped barrier is changed.
void registerDropRepeatedCollectiveBarriersPass();

}  // namespace mosaic::gpu

#endif  // JAXLIB_MOSAIC_GPU_COLLECTIVE_BARRIERS_H_
