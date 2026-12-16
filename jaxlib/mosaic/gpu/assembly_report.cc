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

#include "jaxlib/mosaic/gpu/assembly_report.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/cuda/compilation_options.h"
#include "xla/stream_executor/cuda/compilation_provider.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/stream_executor/kernel_stats.h"

namespace mosaic {
namespace gpu {

namespace {

namespace se = ::stream_executor;

// What precedes a performance-loss note's message, after its code.
constexpr absl::string_view kLoss = ") Potential Performance Loss: ";

// The PTX pragma letting ptxas spill registers to shared memory (CUDA 13),
// spills `--warn-on-spills` does not report.
constexpr absl::string_view kSharedMemorySpilling = "\"enable_smem_spilling\"";

// Each line of `ptx` without its comment.
std::vector<absl::string_view> CodeLines(absl::string_view ptx) {
  std::vector<absl::string_view> lines;
  for (absl::string_view line : absl::StrSplit(ptx, '\n')) {
    lines.push_back(line.substr(0, line.find("//")));
  }
  return lines;
}

// The name of each kernel entry `ptx` defines (`.entry <name>`), in order:
// every `.entry` directive, however its code lays them out across lines.
std::vector<std::string> EntryNames(absl::string_view ptx) {
  constexpr absl::string_view kEntry = ".entry";
  std::string code = absl::StrJoin(CodeLines(ptx), "\n");
  std::vector<std::string> names;
  absl::string_view rest = code;
  for (size_t at = rest.find(kEntry); at != absl::string_view::npos;
       at = rest.find(kEntry)) {
    bool directive =
        (at == 0 || absl::ascii_isspace(rest[at - 1])) &&
        at + kEntry.size() < rest.size() &&
        absl::ascii_isspace(rest[at + kEntry.size()]);
    rest.remove_prefix(at + kEntry.size());
    if (directive) {
      rest = absl::StripLeadingAsciiWhitespace(rest);
      names.emplace_back(rest.substr(0, rest.find_first_of(" \t\r\n(")));
    }
  }
  return names;
}

}  // namespace

std::vector<PtxasNote> PtxasNotes(absl::string_view log) {
  std::vector<PtxasNote> notes;
  for (absl::string_view line : absl::StrSplit(log, '\n')) {
    size_t loss = line.find(kLoss);
    size_t open = line.rfind("(C", loss);
    if (loss == absl::string_view::npos || open == absl::string_view::npos) {
      continue;
    }
    notes.push_back({std::string(line.substr(open + 1, loss - open - 1)),
                     std::string(absl::StripTrailingAsciiWhitespace(
                         line.substr(loss + kLoss.size())))});
  }
  return notes;
}

se::cuda::CompilationOptions AssemblyOptions() {
  se::cuda::CompilationOptions options;
  options.dump_compilation_log = true;
  options.generate_line_info = true;
  if (const char* extra_flags = std::getenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS");
      extra_flags != nullptr) {
    options.additional_ptxas_flags =
        absl::StrSplit(extra_flags, ' ', absl::SkipEmpty());
  }
  return options;
}

std::optional<int64_t> SpilledBytes(absl::string_view ptx, int64_t entries,
                                    const ::ModuleStats& stats) {
  for (absl::string_view code : CodeLines(ptx)) {
    if (absl::StrContains(code, ".pragma") &&
        absl::StrContains(code, kSharedMemorySpilling)) {
      return std::nullopt;
    }
  }
  if (entries != 1) {
    return std::nullopt;
  }
  int64_t spilled = 0;
  for (const auto& [function, kernel] : stats) {
    spilled += kernel.store_bytes_spilled + kernel.load_bytes_spilled;
  }
  return spilled;
}

absl::StatusOr<AssemblyReport> AssembleReported(
    const se::cuda::CompilationProvider& provider,
    const se::CudaComputeCapability& cc, absl::string_view ptx) {
  ABSL_ASSIGN_OR_RETURN(se::cuda::Assembly assembly,
                        provider.Compile(cc, ptx, AssemblyOptions()));
  if (!assembly.compilation_log.has_value()) {
    return absl::InternalError("ptxas kept no report of the assembly");
  }
  std::vector<std::string> entries = EntryNames(ptx);
  AssemblyReport report;
  report.spilled_bytes =
      SpilledBytes(ptx, entries.size(), assembly.module_stats);
  if (entries.size() == 1) {
    ABSL_ASSIGN_OR_RETURN(
        se::cuda::CudaKernelFuncAttributes attributes,
        se::cuda::ParseFuncAttributesFromCubin(assembly.cubin, entries[0], cc));
    report.registers = attributes.num_regs;
  }
  report.notes = PtxasNotes(*assembly.compilation_log);
  report.cubin = std::move(assembly.cubin);
  return report;
}

}  // namespace gpu
}  // namespace mosaic
