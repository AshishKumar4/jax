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

#ifndef JAXLIB_MOSAIC_GPU_ASSEMBLY_REPORT_H_
#define JAXLIB_MOSAIC_GPU_ASSEMBLY_REPORT_H_

// What ptxas made of a kernel's PTX, read one way wherever Mosaic GPU reads it:
// its assembly-to-binary pass (`assembly_to_binary.h`), which keeps it on a
// compiled kernel's module, and the Python module's `assembly_report`, which
// states it of PTX a caller holds.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/cuda/compilation_options.h"
#include "xla/stream_executor/cuda/compilation_provider.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/kernel_stats.h"

namespace mosaic {
namespace gpu {

// A note ptxas made of a loss of performance in a kernel's assembly: its code
// (`C7515`) and its message, as ptxas states them.
struct PtxasNote {
  std::string code;
  std::string message;
};

// Each note of a loss of performance ptxas's report `log` of a module's
// assembly states, in order (`ptxas warning : (C7515) Potential Performance
// Loss: <message>`).
std::vector<PtxasNote> PtxasNotes(absl::string_view log);

// The options Mosaic GPU assembles a kernel's PTX with: ptxas's report kept
// (its notes and spills are read from it), line information, and the flags
// JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS names.
stream_executor::cuda::CompilationOptions AssemblyOptions();

// The bytes ptxas spilled assembling `ptx`, which defines `entries` kernel
// entries, known where it defines one, every function of it then that entry or
// one it calls: its functions' spill stores and loads together (`stats`, read
// from the spill warnings Mosaic GPU's compilation providers ask ptxas for, so
// a function it holds none of spilled nothing; a stack frame its functions' own
// locals take, libdevice's sinf range reduction's, is none of them). Unknown
// where `ptx` lets ptxas spill to shared memory, which no warning reports.
std::optional<int64_t> SpilledBytes(absl::string_view ptx, int64_t entries,
                                    const ::ModuleStats& stats);

// What ptxas made of a kernel's PTX (`AssembleReported`).
struct AssemblyReport {
  // The binary it assembled.
  std::vector<uint8_t> cubin;
  // The registers a thread of the PTX's one kernel entry runs at, as the binary
  // states them (its launch's, which its callees' fit within); absent where
  // the PTX defines another number of entries.
  std::optional<int> registers;
  // The bytes it spilled (`SpilledBytes`), as a compiled kernel's record
  // states them (`MosaicGpuKernelProto.spilled_bytes`).
  std::optional<int64_t> spilled_bytes;
  // Its notes of a loss of performance (`PtxasNotes`).
  std::vector<PtxasNote> notes;
};

// `ptx` assembled by `provider` for `cc` as Mosaic GPU assembles a kernel's
// (`AssemblyOptions`), the PTX as given, and what ptxas made of it.
absl::StatusOr<AssemblyReport> AssembleReported(
    const stream_executor::cuda::CompilationProvider& provider,
    const stream_executor::CudaComputeCapability& cc, absl::string_view ptx);

}  // namespace gpu
}  // namespace mosaic

#endif  // JAXLIB_MOSAIC_GPU_ASSEMBLY_REPORT_H_
