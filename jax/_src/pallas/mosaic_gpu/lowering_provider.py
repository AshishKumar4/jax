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
"""A provider of Pallas Mosaic GPU lowerings made elsewhere.

Lowering a kernel to a Mosaic GPU module takes about half a second, and a
program lowers its kernels again in every process. A provider set with
``set_provider`` is asked for each kernel's lowering before it is made
(``Provider.lookup``) and handed each one made (``Provider.store``), as an
artifact: the lowering as its custom call consumes it (``serialized``), with no
MLIR module of its own. What a lowering is given and reads of the process is in
its request (``Request``); which of those decide a lowering, and whether one
made by another process may stand for it, is the provider's to say. With none
set, every kernel is lowered as it is without one.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import threading
from typing import Any, Protocol

from jax._src import core as jax_core
from jax._src import dtypes
from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax._src.pallas.mosaic_gpu import lowering
import jax.experimental.mosaic.gpu as mgpu
from jax.experimental.mosaic.gpu import core as mgpu_core
from jax.experimental.mosaic.gpu import lowering_inputs as mgpu_lowering_inputs
from jax.experimental.mosaic.gpu import utils as mgpu_utils
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class Request:
  """A kernel's lowering as it is asked for: what the lowering is given, and
  what it reads of the process (``inputs``, held fixed while it lowers). Its
  ``params`` hold no caller metadata, which the kernel's call carries and no
  lowering reads (``CompilerParams.metadata``)."""

  name: str
  jaxpr: jax_core.Jaxpr
  in_shapes: tuple[jax_core.ShapedArray, ...]
  out_shapes: tuple[jax_core.ShapedArray, ...]
  params: gpu_core.CompilerParams
  gpu_mesh: gpu_core.Mesh
  jax_mesh: Any
  inputs: mgpu_lowering_inputs.LoweringInputs


class Provider(Protocol):

  def lookup(self, request: Request) -> bytes | None:
    """The artifact of the lowering ``request`` asks for, or None."""

  def store(self, request: Request, artifact: bytes) -> None:
    """Keeps ``artifact``, the lowering made for ``request``."""


_provider: Provider | None = None
_lock = threading.Lock()


def set_provider(provider: Provider | None) -> Provider | None:
  """Sets the process's provider (None: none), and returns the one it replaces."""
  global _provider
  with _lock:
    previous, _provider = _provider, provider
  return previous


_VERSION = 1


def _plain(shapes: Sequence[Any]) -> list[list[Any]]:
  def name(dtype):
    if isinstance(dtype, dtypes.ExtendedDType):
      dtype = jax_core.physical_element_aval(dtype).dtype
    return np.dtype(dtype).name
  return [[[int(d) for d in s.shape], name(s.dtype)] for s in shapes]


def _structs(plain: Sequence[Any]) -> tuple[Any, ...]:
  import jax
  return tuple(jax.ShapeDtypeStruct(tuple(shape), np.dtype(dtype))
               for shape, dtype in plain)


def serialized(result: lowering.LoweringResult) -> bytes:
  """``result``, a lowering made with no profiler and holding its serialized
  kernel, as an artifact: a JSON header line, then the kernel's bytecode."""
  kernel = result.serialized
  if kernel is None or result.profiler_spec is not None:
    raise ValueError("only a serialized, unprofiled lowering is an artifact")
  symmetric = kernel.symmetric_memory_args
  header = {
      "version": _VERSION,
      "grid": [int(g) for g in result.grid],
      "block": [int(b) for b in result.block],
      "new_out_shapes": _plain(result.new_out_shapes),
      "gmem_scratch_shapes": _plain(result.gmem_scratch_shapes),
      "use_barrier_semaphore": result.use_barrier_semaphore,
      "forward_compatible": kernel.forward_compatible,
      "kernel_id": kernel.kernel_id.hex(),
      "resources": kernel.resources,
      "sym_name": kernel.sym_name,
      "has_communication": kernel.has_communication,
      "uses_collective_metadata": kernel.uses_collective_metadata,
      "symmetric_memory_args": None if symmetric is None else list(symmetric),
  }
  return json.dumps(header, sort_keys=True).encode() + b"\n" + kernel.module_asm


def deserialized(artifact: bytes) -> lowering.LoweringResult:
  """The lowering an artifact holds, with no module: its custom call is made
  from the serialized kernel. Raises ValueError for one of no known form."""
  line, newline, module_asm = artifact.partition(b"\n")
  try:
    header = json.loads(line) if newline else None
  except (ValueError, RecursionError) as e:
    raise ValueError("an artifact's header is not JSON") from e
  if not isinstance(header, dict) or header.get("version") != _VERSION:
    raise ValueError("an artifact of no known version")
  try:
    symmetric = header["symmetric_memory_args"]
    kernel = mgpu_core.SerializedKernel(
        forward_compatible=header["forward_compatible"],
        module_asm=module_asm,
        kernel_id=bytes.fromhex(header["kernel_id"]),
        resources=header["resources"],
        sym_name=header["sym_name"],
        has_communication=header["has_communication"],
        uses_collective_metadata=header["uses_collective_metadata"],
        symmetric_memory_args=None if symmetric is None else tuple(symmetric),
    )
    return lowering.LoweringResult(
        None, tuple(header["grid"]), tuple(header["block"]),
        _structs(header["new_out_shapes"]), None,
        _structs(header["gmem_scratch_shapes"]),
        use_barrier_semaphore=header["use_barrier_semaphore"],
        serialized=kernel,
    )
  except (KeyError, TypeError) as e:
    raise ValueError(f"an artifact's header lacks a field: {e}") from e


_UNREADABLE = (ValueError, RuntimeError, IndexError)


def _inputs(jax_mesh: Any) -> mgpu_lowering_inputs.LoweringInputs | None:
  """What a lowering reads of the process, read once; None where one cannot be
  read, so the lowering reads the process itself."""
  try:
    return mgpu_lowering_inputs.LoweringInputs(
        arch=mgpu_utils._infer_arch(),
        max_smem_bytes=int(mgpu_core._max_smem_bytes()),
        single_process_multi_device_topology=bool(
            mgpu_core.is_single_process_multi_device_topology()),
        nvshmem_available=bool(mgpu_core.is_nvshmem_available()),
        mesh=jax_mesh,
        known_multihost_mesh=bool(mgpu_core._is_known_multihost_mesh(jax_mesh)),
        smem_size_bound=mgpu_core._SMEM_SIZE_BOUND,
    )
  except _UNREADABLE:
    return None


def _provided(params: gpu_core.CompilerParams, context: ir.Context) -> bool:
  """Whether a lowering may come from a provider: none that names a path of
  this process (a profiler's) or dumps its passes as it lowers."""
  if params.profile_space:
    return False
  dumps = mgpu.dialect.get_or_set_dump_options(
      ir.Module.create(ir.Location.unknown(context)))
  return not (dumps.mlir_passes or dumps.constraint_system)


def lower_unpipelined_jaxpr_to_module(
    ctx: mlir.LoweringRuleContext,
    gpu_mesh: gpu_core.Mesh,
    jax_mesh: Any,
    jaxpr: jax_core.Jaxpr,
    in_shapes: Sequence[jax_core.ShapedArray],
    out_shapes: Sequence[jax_core.ShapedArray],
    params: gpu_core.CompilerParams,
    *,
    outer_traceback: Any = None,
) -> lowering.LoweringResult:
  """``lowering.lower_unpipelined_jaxpr_to_module``, its lowering asked of the
  process's provider first and handed to it once made."""
  provider = _provider
  context = ctx.module_context.context
  inputs = None
  if provider is not None and _provided(params, context):
    inputs = _inputs(jax_mesh)
  if provider is None or inputs is None:
    return lowering.lower_unpipelined_jaxpr_to_module(
        gpu_mesh, jax_mesh, jaxpr, in_shapes, out_shapes, params,
        outer_traceback=outer_traceback,
    )
  request = Request(
      name=jaxpr.debug_info.func_name, jaxpr=jaxpr, in_shapes=tuple(in_shapes),
      out_shapes=tuple(out_shapes),
      params=dataclasses.replace(params, metadata=b""), gpu_mesh=gpu_mesh,
      jax_mesh=jax_mesh, inputs=inputs,
  )
  if (artifact := provider.lookup(request)) is not None:
    try:
      return deserialized(artifact)
    except ValueError:
      pass  # Lowered afresh, and the provider handed the lowering made.
  # Lowered with what it reads held fixed and no source location, so the
  # artifact stands for another process's call of it: the serialized kernel is
  # made once, for this call and the artifact alike.
  with mgpu_lowering_inputs.using(inputs), ir.Location.unknown(context):
    result = lowering.lower_unpipelined_jaxpr_to_module(
        gpu_mesh, jax_mesh, jaxpr, in_shapes, out_shapes, params,
        outer_traceback=None,
    )
  assert result.module is not None
  kernel = mgpu_core.serialized_kernel(result.module, ctx.is_forward_compat())
  result = dataclasses.replace(result, serialized=kernel)
  provider.store(request, serialized(result))
  return result
