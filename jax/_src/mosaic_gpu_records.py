# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A compiled Mosaic GPU kernel's record (`mosaic.gpu.MosaicGpuKernelProto`), read by
the Mosaic GPU extension through the schema it is built with: what a serialized
executable keeps of each kernel (its binary, its function's name, the dynamic
shared memory its launch asks for, its cluster, what its assembler reported, the
scratch a Pallas lowering estimated it allocates)."""

from __future__ import annotations

from typing import Any


def kernel_record(serialized: bytes) -> dict[str, Any] | None:
  """`serialized` read as a Mosaic GPU kernel's record: its compiler facts by
  name (kernel_name, gpu_binary, smem_bytes, cluster_size, spilled_bytes,
  assembler_notes as (code, message) pairs, smem_scratch_bytes,
  tmem_scratch_cols, tmem_collective_scratch_cols; each optional one None where
  the record holds none); None where it is no such record (it does not parse as
  one, holds a field the schema does not name, or names no kernel)."""
  from jax._src.lib import mosaic_gpu

  return mosaic_gpu._mosaic_gpu_ext.kernel_record(serialized)


def assembly_report(
    ptx: str, compute_capability: str, ptxas: str
) -> tuple[bytes, int | None, int | None, list[tuple[str, str]]]:
  """What the ptxas at `ptxas` makes of the PTX `ptx` for `compute_capability`
  ("9.0a"), assembled as Mosaic GPU assembles a kernel's, the PTX as given: its
  binary, the registers a thread of its one kernel entry runs at, the bytes it
  spilled as a kernel's record states them (`kernel_record`'s spilled_bytes),
  each None where it is not known (the PTX defines another number of entries,
  or lets ptxas spill to shared memory), and its notes of a loss of
  performance as (code, message) pairs, in ptxas's order."""
  from jax._src.lib import mosaic_gpu

  return mosaic_gpu._mosaic_gpu_ext.assembly_report(
      ptx, compute_capability, ptxas
  )
