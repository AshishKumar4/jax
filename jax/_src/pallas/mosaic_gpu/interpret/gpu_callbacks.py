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

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import dataclasses
import functools
import inspect
import itertools
import math
import threading
from typing import Any

import jax
from jax import numpy as jnp
from jax._src import callback
from jax._src import config
from jax._src import source_info_util
from jax._src.pallas.mosaic.interpret import thread_map
from jax._src.pallas.mosaic.interpret import utils as interpret_utils
from jax._src.pallas.mosaic_gpu import core as mosaic_gpu_core
from jax._src.pallas.mosaic_gpu import primitives as gpu_primitives
from jax._src.pallas.mosaic_gpu.interpret import shared_memory as memory
from jax._src.pallas.mosaic_gpu.interpret.race_detection_state import GPURaceDetectionState
from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams
from jax._src.pallas.mosaic_gpu.interpret.shared_memory import HostAllocationKey
from jax._src.pallas.mosaic_gpu.interpret.shared_memory import HostAllocationRequest
from jax._src.state import indexing
from jax._src.state import types as state_types
from jax.experimental.mosaic import gpu as mgpu
import numpy as np


def is_gmem_memory_space(space: mosaic_gpu_core.MemorySpace | None) -> bool:
  return space is None or space == mosaic_gpu_core.MemorySpace.GMEM


_shared_memory: memory.GPUSharedMemory | None = None
_shared_memory_init_lock = threading.Lock()
# Signalled when `_shared_memory` is cleared. A kernel's interpretation admits
# its own devices to the live shared memory and no more: the initialization of
# another kernel (one running concurrently, e.g. a second execution of a program
# under asynchronous dispatch, or from another Python thread) waits until the
# live one is cleaned up, rather than joining (and corrupting) its memory.
_shared_memory_cleared = threading.Condition(_shared_memory_init_lock)
_shared_memory_devices_joined = 0
# The execution whose kernel holds the shared memory (`_initialize_shared_memory`).
_live_execution: int | None = None
_execution_tickets = itertools.count()
_races: GPURaceDetectionState | None = None


def _get_shared_memory() -> memory.GPUSharedMemory:
  assert _shared_memory is not None
  return _shared_memory


def _clear_shared_memory():
  global _shared_memory, _shared_memory_devices_joined
  with _shared_memory_cleared:
    _shared_memory = None
    _shared_memory_devices_joined = 0
    _shared_memory_cleared.notify_all()


def get_races() -> GPURaceDetectionState:
  assert _races is not None
  return _races


def reset_gpu_interpret_mode_state():
  """Resets all global, shared state used by GPU interpret mode.

  GPU interpret mode uses global, shared state for simulating memory buffers,
  for race detection, etc., when interpreting a kernel. Normally, this shared
  state is cleaned up after a kernel is interpreted.

  If an exception is thrown while interpreting a kernel, the shared memory is
  also cleaned up (once all threads interpreting the kernel have observed the
  failure), but the race detection state of the failed kernel is kept. If the
  clean-up did not run (e.g. because interpreting the kernel was interrupted),
  the shared state must be reset before any further kernels are interpreted.
  """
  global _shared_memory, _races, _shared_memory_devices_joined
  with _shared_memory_cleared:
    _shared_memory = None
    _races = None
    _shared_memory_devices_joined = 0
    _shared_memory_cleared.notify_all()


TOKEN_SHAPE_DTYPE = jax.ShapeDtypeStruct((), jnp.int32)


def fail(e: Exception, token, device_id: int | None = None):
  failed_thread = memory.Device(device_id) if device_id is not None else None
  shared_memory = _get_shared_memory()
  shared_memory.set_failed(
      e, failed_thread, top_level=int(token) == thread_map.TOP_LEVEL_TOKEN_VALUE
  )


# Names of parameters (of the callbacks decorated with `fail_on_exception`)
# that identify the thread or device on which the callback is running.
_COMPUTE_UNIT_PARAM_NAMES = ("thread", "warpgroup", "compute_unit", "device")


def fail_on_exception(func):
  @functools.wraps(func)
  def wrapper(*args, **kwargs):
    shared_memory = _get_shared_memory()

    try:
      shared_memory.check_failed()
      return func(*args, **kwargs)
    except Exception as e:
      try:
        arguments = inspect.signature(func).bind(*args, **kwargs).arguments
      except TypeError:
        # `func` was called with invalid arguments.
        arguments = {}

      token = arguments.get("token")
      is_top_level = token is not None and int(token) == thread_map.TOP_LEVEL_TOKEN_VALUE

      compute_unit = None
      for name in _COMPUTE_UNIT_PARAM_NAMES:
        compute_unit = arguments.get(name)
        if isinstance(arguments.get(name), (memory.Warpgroup, memory.Warp, memory.Device)):
          compute_unit = arguments.get(name)
          break

      shared_memory.set_failed(
          e,
          compute_unit,
          top_level=is_top_level,
      )
      raise

  return wrapper


def ordering_barrier(token):
  return token


# Below we define pairs of _callback_ functions. Each pair consists of
#
#   (1) a module-private function, e.g. `_initialize_shared_memory`, and
#   (2) a thin wrapper around the this module-private function, e.g.
#       `call_initialize_shared_memory`.
#
# The module-private function (1) runs in the Python ("host") process and
# manages interaction of the interpreted Pallas kernel with the memory system,
# represented by the module-global `SharedMemory` object `_shared_memory`.
#
# The wrapper function (2) is to be called from the interpreted Pallas kernel
# (that is simulating a "device", or thread). It serves as the interface between
# the "device" kernel and the "host" memory system and merely passes arguments
# on to the corresponding function (1).


def _execution_ticket(token):
  """A number no other device's call returns: an execution's devices take the
  greatest of theirs as its identity (`call_execution_id`)."""
  del token
  return np.int32(next(_execution_tickets) % np.iinfo(np.int32).max)


def call_execution_id(token, axis_names):
  """The identity of the execution interpreting this kernel: the same on each of
  its devices (`axis_names`' collective), another for every other execution."""
  ticket = callback.io_callback_numpy_inputs(
      _execution_ticket, TOKEN_SHAPE_DTYPE, token)
  return jax.lax.pmax(ticket, tuple(axis_names)) if axis_names else ticket


def _initialize_shared_memory(
    *,
    token: jax.Array,
    execution_id: jax.Array,
    num_gpus: jax.Array,
    num_threads_per_block: jax.Array,
    num_blocks_per_cluster: jax.Array,
    interpret_params: InterpretGPUParams,
):
  global _shared_memory, _races, _shared_memory_devices_joined, _live_execution

  execution = int(execution_id)
  num_gpus_as_int = int(num_gpus)
  num_threads_per_block_as_int = int(num_threads_per_block)
  num_blocks_per_cluster_as_int = int(num_blocks_per_cluster)
  del execution_id, num_gpus, num_threads_per_block, num_blocks_per_cluster

  with _shared_memory_cleared:
    # The live kernel's memory and barriers are its execution's alone: another
    # execution's device waits for its clean-up, as does any once every device
    # of the live kernel has joined. Counting joins alone admitted another
    # execution's devices beside the live one's, which then shared its memory
    # and barriers, or deadlocked waiting for each other's.
    while _shared_memory is not None and (
        execution != _live_execution
        or _shared_memory_devices_joined >= _shared_memory.num_devices
    ):
      _shared_memory_cleared.wait()
    _shared_memory_devices_joined += 1
    if _shared_memory is None:
      _live_execution = execution
      _races = GPURaceDetectionState(on_race=interpret_params.on_race)
      _shared_memory = memory.GPUSharedMemory(
          num_devices=num_gpus_as_int,
          num_threads_per_block=num_threads_per_block_as_int,
          num_blocks_per_cluster=num_blocks_per_cluster_as_int,
          num_tma_threads_per_device=interpret_params.num_tma_threads_per_device,
          out_of_bounds_reads=interpret_params.out_of_bounds_reads,
          # TODO(nrink): Support different DMA execution modes on GPU.
          dma_execution_mode="eager",
          uninitialized_memory=interpret_params.uninitialized_memory,
          detect_races=interpret_params.detect_races,
          barrier=threading.Barrier(num_gpus_as_int, action=lambda: None),
          clean_up_barrier=threading.Barrier(
              num_gpus_as_int, action=_clear_shared_memory
          ),
          logging_mode=interpret_params.logging_mode,
      )
  return token


def call_initialize_shared_memory(
    *,
    token: jax.Array,
    execution_id: jax.Array,
    num_gpus: jax.Array,
    num_threads_per_block: jax.Array,
    num_blocks_per_cluster: jax.Array,
    interpret_params: InterpretGPUParams,
):
  return callback.io_callback_numpy_inputs(
      functools.partial(
          _initialize_shared_memory,
          interpret_params=interpret_params,
      ),
      TOKEN_SHAPE_DTYPE,
      token=token,
      execution_id=execution_id,
      num_gpus=num_gpus,
      num_threads_per_block=num_threads_per_block,
      num_blocks_per_cluster=num_blocks_per_cluster,
  )


@fail_on_exception
def _clean_up_shared_memory(token):
  shared_memory = _get_shared_memory()
  shared_memory.clean_up_barrier.wait()
  return token


def call_clean_up_shared_memory(token):
  return callback.io_callback_numpy_inputs(
      _clean_up_shared_memory, TOKEN_SHAPE_DTYPE, token
  )


@fail_on_exception
def _update_clocks_for_device_barrier(token, device: memory.Device):
  shared_memory = _get_shared_memory()
  shared_memory.update_clocks_for_device_barrier(device)
  return token


def call_update_clocks_for_device_barrier(token, device: memory.Device):
  return callback.io_callback_numpy_inputs(
      _update_clocks_for_device_barrier,
      TOKEN_SHAPE_DTYPE,
      token,
      device,
  )


@fail_on_exception
def _make_allocation_request_array(
    *,
    token: jax.Array,
    compute_unit: memory.Thread | memory.Device,
    memory_space_id: int,
    initial_ref_count: int = 1,
) -> tuple[jax.Array, np.ndarray]:
  thread_id, block_id = (
      # TODO(paulbib): Support warp specialization
      (compute_unit.warpgroup_id, compute_unit.block_id)
      if isinstance(compute_unit, memory.Thread)
      else (0, 0)
  )
  return token, HostAllocationRequest(
      memory_space_id=memory_space_id,
      device_id=compute_unit.device_id,
      block_id=block_id,
      thread_id=thread_id,
      initial_ref_count=initial_ref_count,
  ).as_np_array


def call_make_allocation_request_array(
    *,
    token: jax.Array,
    compute_unit: memory.Thread | memory.Device,
    memory_space_id: int,
    initial_ref_count: int = 1,
) -> tuple[jax.Array, jax.Array]:
  return callback.io_callback_numpy_inputs(
      _make_allocation_request_array,
      (TOKEN_SHAPE_DTYPE, HostAllocationRequest.shape_and_dtype()),
      token=token,
      compute_unit=compute_unit,
      memory_space_id=memory_space_id,
      initial_ref_count=initial_ref_count,
      # The callback has no side-effect, so we allow this to be reordered
      # relative to other callbacks.
      ordered=False,
  )


@fail_on_exception
def _allocate_buffer_for_all_threads(
    token: jax.Array,
    mesh_location: memory.MeshLocation | None,
    device: memory.Device,
    allocation_request_as_array: jax.Array,
    value: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
) -> tuple[jax.Array, np.ndarray]:
  """Allocates a buffer for the given `allocation_request`.

  While only a single buffer is allocated, we increment the next buffer ID on
  `_shared_memory` for all threads. (This is analogous to the behavior when
  interpreting TPU kernels with multiple cores per TPU device.)

  Args:
    allocation_request_as_array: Array that converts into an
      `HostAllocationRequest` with `thread_id`/`block_id` set to zero.
    value: Array of values to initialize the allocated buffer with.

  Returns:
    `AllocationKey` to refer to the allocated buffer.

  Raises:
    ValueError: If `thread_id`/`block_id` in `allocation_request` is not zero.
  """
  allocation_request = HostAllocationRequest.from_array(
      allocation_request_as_array
  )
  del allocation_request_as_array

  if allocation_request.thread_id != 0:
    raise ValueError(
        "`thread_id` must be zero when allocating a buffer for all threads"
    )
  if allocation_request.block_id != 0:
    raise ValueError(
        "`block_id` must be zero when allocating a buffer for all threads"
    )
  assert allocation_request.memory_space_id != memory.get_memory_space_idx(
      mosaic_gpu_core.MemorySpace.REGS
  )

  shared_memory = _get_shared_memory()

  key: HostAllocationKey | None = None
  buffer_id: int | None = None
  for thread in shared_memory.concurrent_threads(device):
    buffer_id_for_thread_id = shared_memory.get_next_buffer_id(thread)
    if not buffer_id:
      buffer_id = buffer_id_for_thread_id
    else:
      # We keep the buffer ids in sync across all threads. This implies, in
      # particular, that every instance of the assignment to `key` below assigns
      # an `AllocationKey` object with the same attributes.
      assert buffer_id == buffer_id_for_thread_id

    key = HostAllocationKey(
        memory_space_id=allocation_request.memory_space_id,
        device_id=allocation_request.device_id,
        block_id=0,
        thread_id=0,
        initial_ref_count=allocation_request.initial_ref_count,
        buffer_id=buffer_id,
    )
    ref_count = allocation_request.initial_ref_count
    # We rely on the fact that `allocate_buffer` will not allocate a new buffer
    # if one with the same key already exists.
    shared_memory.allocate_buffer(
        key,
        ref_count=ref_count,
        value=np.array(value),
        logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info),
    )

  # We expect the `for`-loop above to have executed its body at least once.
  assert key is not None
  return token, key.as_np_array


def call_allocate_buffer_for_all_threads(
    token: jax.Array,
    mesh_location: memory.MeshLocation | None,
    device: memory.Device,
    allocation_request_as_array: jax.Array,
    value: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
) -> tuple[jax.Array, jax.Array]:
  return callback.io_callback_numpy_inputs(
      functools.partial(
          _allocate_buffer_for_all_threads, source_info=source_info
      ),
      (TOKEN_SHAPE_DTYPE, HostAllocationKey.shape_and_dtype()),
      token,
      mesh_location,
      device,
      allocation_request_as_array,
      value,
  )


@fail_on_exception
def _allocate_buffer(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_request_as_array: jax.Array,
    value: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
) -> tuple[jax.Array, np.ndarray]:
  """Allocates a buffer for the given `allocation_request`.

  Args:
    allocation_reques_as_array: Array that converts into a
      `HostAllocationRequest`.
    value: Array of values to initialize the allocated buffer with.
    source_info: Information about the source code location of the allocation.

  Returns:
    `AllocationKey` to refer to the allocated buffer.
  """
  allocation_request = HostAllocationRequest.from_array(
      allocation_request_as_array
  )
  del allocation_request_as_array

  shared_memory = _get_shared_memory()

  if allocation_request.memory_space_id == memory.get_memory_space_idx(
      mosaic_gpu_core.MemorySpace.REGS
  ):
    # For barrier and buffer identifiers to line up across threads, we rely on
    # each thread making the same sequence of allocations.  But threads are
    # permitted to make different REGS allocations, so we use a different
    # sequence of integer identifiers for REGS allocations.
    buffer_id = shared_memory.get_next_wgmma_accumulator_id(thread)
  else:
    buffer_id = shared_memory.get_next_buffer_id(thread)

  key = HostAllocationKey(
      memory_space_id=allocation_request.memory_space_id,
      device_id=allocation_request.device_id,
      block_id=allocation_request.block_id,
      thread_id=allocation_request.thread_id,
      initial_ref_count=allocation_request.initial_ref_count,
      buffer_id=buffer_id,
  )
  ref_count = allocation_request.initial_ref_count
  shared_memory.allocate_buffer(
      key,
      ref_count=ref_count,
      value=np.array(value),
      logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info,),
  )
  return token, key.as_np_array


def call_allocate_buffer(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_request_as_array: jax.Array,
    value: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
) -> tuple[jax.Array, jax.Array]:
  return callback.io_callback_numpy_inputs(
      functools.partial(_allocate_buffer, source_info=source_info),
      (TOKEN_SHAPE_DTYPE, HostAllocationKey.shape_and_dtype()),
      token,
      mesh_location,
      thread,
      allocation_request_as_array,
      value,
  )


@fail_on_exception
def _deallocate_buffer(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
):
  """Decreases the reference count of the buffer with `allocation_key` (Deallocates the buffer if its reference count becomes zero)."""
  allocation_key = HostAllocationKey.from_array(allocation_key_as_array)
  del allocation_key_as_array
  shared_memory = _get_shared_memory()

  shared_memory.deallocate_buffer(
      allocation_key,
      logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info),
  )
  return token


def call_deallocate_buffer(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
):
  return callback.io_callback_numpy_inputs(
      functools.partial(_deallocate_buffer, source_info=source_info),
      TOKEN_SHAPE_DTYPE,
      token,
      mesh_location,
      thread,
      allocation_key_as_array,
  )


def _handle_out_of_bounds_read(
    ret: np.ndarray | None,
    full_read_shape: tuple[int, ...],
    shape: Sequence[int],
    dtype: np.dtype,
    allocation_key: HostAllocationKey,
    read_range: interpret_utils.Access,
    shared_memory: memory.GPUSharedMemory,
    source_info,
    input_name: str | None,
    block_indices: tuple[int, ...] | None,
    grid_loop_idx: tuple[int, ...] | None,
) -> np.ndarray:
  """Handles out-of-bounds read based on shared_memory configuration."""
  if shared_memory.out_of_bounds_reads == "raise":
    if source_info is None:
      ctx = contextlib.nullcontext()
    else:
      ctx = source_info_util.user_context(
          traceback=source_info.traceback, name_stack=source_info.name_stack
      )
    with ctx:
      if input_name is None:
        raise IndexError(
            f"Out-of-bounds read of {allocation_key}:"
            f" reading [{read_range}] but buffer has shape {shape}."
        )
      else:
        # Different error message when we are reading a block of an input,
        # to copy it to a buffer before invoking the kernel body.
        raise IndexError(
            f"Out-of-bounds block index {block_indices} for {allocation_key},"
            f' input "{input_name}" in iteration {grid_loop_idx}:'
            f" reading [{read_range}] but input has shape {shape}."
        )
  # out_of_bounds_reads == "uninitialized"
  uninit_array = np.full(
      full_read_shape,
      interpret_utils.get_uninitialized_value(
          dtype, shared_memory.uninitialized_memory
      ),
      dtype=dtype,
  )
  if ret is None:
    return uninit_array
  else:
    uninit_array[tuple(slice(s) for s in ret.shape)] = ret
    return uninit_array


def _is_dynamic(indexer: indexing.NDIndexer) -> bool:
  return any(
      isinstance(idx, indexing.Slice)
      and (idx.is_dynamic_start or idx.is_dynamic_size)
      for idx in indexer.indices
  )


def _validate_transforms(transforms):
  for transform in transforms:
    match transform:
      case indexing.NDIndexer():
        if _is_dynamic(transform):
          raise ValueError(
              "Dynamic indexing not supported in GPU interpret mode"
          )
      case state_types.TransposeTransform():
        pass
      case _:
        raise ValueError(f"Unsupported transform: {transform}")


class _Packed:
  """An access's arguments packed for its callback: every integer or boolean
  array among them (a buffer's key, a location's coordinates, a dynamic index)
  in one vector, which crosses to the host as one operand, any other array as
  an operand of its own (`operands`).

  At run time the arguments are rebuilt from the operands, each array leaf as
  the callback was handed it before (its dtype and shape), and decoded
  (`decode`) once for each distinct vector where no other operand crosses: an
  access's key, location and indices are rebuilt once, not at every access
  (each callback otherwise rebuilds every pytree it is handed). It holds no
  traced value.
  """

  def __init__(self, args: Any, decode: Callable[..., Any]):
    leaves, self._tree = jax.tree.flatten(args)
    self._dtype = np.dtype(jnp.int64 if config.enable_x64.value else jnp.int32)
    self._leaves: list[Any] = []
    self._slots: list[tuple[int, int, tuple[int, ...], np.dtype]] = []
    self._others: list[int] = []
    vectors, others, offset = [], [], 0
    for position, leaf in enumerate(leaves):
      if isinstance(leaf, (int, np.integer)):
        self._leaves.append(leaf)  # Static: it stays a leaf of the template.
        continue
      self._leaves.append(None)
      dtype = np.dtype(leaf.dtype)
      if not (jnp.issubdtype(dtype, jnp.integer) or dtype == np.bool_):
        self._others.append(position)
        others.append(leaf)
        continue
      self._slots.append((position, offset, tuple(leaf.shape), dtype))
      vectors.append(jnp.ravel(leaf).astype(self._dtype))
      offset += math.prod(leaf.shape)
    self._decode = decode
    self._decoded: dict[tuple[int, ...], Any] = {}
    self._operands = [
        jnp.concatenate(vectors) if vectors else jnp.zeros((0,), self._dtype),
        *others,
    ]

  def operands(self) -> list[jax.Array]:
    """The vector of the arguments' packed leaves, then their other array
    leaves: this trace's, which the instance keeps no longer."""
    operands, self._operands = self._operands, []
    return operands

  def unpacked(self, vector: np.ndarray, *others: np.ndarray) -> Any:
    """The decoded arguments the operands give."""
    values = tuple(vector.tolist())
    decoded = None if others else self._decoded.get(values)
    if decoded is None:
      leaves = list(self._leaves)
      for position, offset, shape, dtype in self._slots:
        leaves[position] = np.asarray(
            values[offset:offset + math.prod(shape)], self._dtype
        ).astype(dtype).reshape(shape)
      for position, other in zip(self._others, others, strict=True):
        leaves[position] = other
      decoded = self._decode(*self._tree.unflatten(leaves))
      if not others:
        if len(self._decoded) >= _DECODED_HELD:
          self._decoded.clear()
        self._decoded[values] = decoded
    return decoded


# The distinct argument vectors an access keeps decoded (`_Packed`): one of a
# kernel's loads reads at most this many places before it decodes afresh.
_DECODED_HELD = 1 << 14


def _decoded_access(mesh_location, allocation_key_as_array, transforms, *rest):
  """An access's arguments as its callback takes them: its buffer's key, its
  transforms with their indices as Python ints, and each index tuple as one."""
  return (
      mesh_location,
      HostAllocationKey.from_array(allocation_key_as_array),
      jax.tree.map(int, transforms),
      *(None if part is None else tuple(int(x) for x in part)
        for part in rest),
  )


@fail_on_exception
def _get(
    token: jax.Array,
    operands: Sequence[np.ndarray],
    clock=None,
    *,
    access: _Packed,
    thread: memory.Thread | None,
    increment_clock: bool = True,
    source_info=None,
    input_name=None,
) -> tuple[jax.Array, np.ndarray]:
  """Performs a read from the buffer `access`'s arguments name (`operands`) from the given device and thread."""
  mesh_location, allocation_key, transforms, block_indices, grid_loop_idx = (
      access.unpacked(*operands)
  )
  _validate_transforms(transforms)

  if input_name is not None:
    # NOTE: input_name, block_indices, and grid_loop_idx are set only if this
    # function is being called to read a block from a pallas_call input (at the
    # start of one iteration of the kernel body).
    assert block_indices is not None
    assert grid_loop_idx is not None

  shared_memory = _get_shared_memory()

  read_range = shared_memory.access(allocation_key, transforms)
  ret, (shape, dtype), clock_ = shared_memory.get_buffer_content(
      allocation_key,
      read_range,
      thread,
      increment_clock=increment_clock,
      logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info),
  )
  clock = clock if clock is not None else clock_

  full_read_shape = read_range.shape

  if (ret is None) or (full_read_shape != ret.shape):
    ret = _handle_out_of_bounds_read(
        ret,
        full_read_shape,
        shape,
        dtype,
        allocation_key,
        read_range,
        shared_memory,
        source_info,
        input_name,
        block_indices,
        grid_loop_idx,
    )

  if shared_memory.detect_races and thread is not None:
    assert clock is not None
    get_races().check_read(
        thread,
        clock.generic_clock,
        allocation_key,
        read_range,
        source_info=source_info,
    )
  return token, ret


def call_get(
    *,
    token: jax.Array,
    result_shape_and_dtype,
    mesh_location: memory.MeshLocation | None,
    thread: memory.Thread | None,
    allocation_key_as_array: jax.Array,
    transforms,
    block_indices=None,
    grid_loop_idx=None,
    clock=None,
    source_info=None,
    input_name=None,
) -> tuple[jax.Array, jax.Array]:
  access = _Packed(
      (mesh_location, allocation_key_as_array, transforms, block_indices,
       grid_loop_idx),
      _decoded_access,
  )
  return callback.io_callback_numpy_inputs(
      functools.partial(
          _get, access=access, source_info=source_info, input_name=input_name
      ),
      (TOKEN_SHAPE_DTYPE, result_shape_and_dtype),
      token,
      access.operands(),
      clock,
      # Its own operand, rebuilt before the access decodes the rest, so a
      # failure there is its thread's (`fail_on_exception`).
      thread=thread,
  )

@fail_on_exception
def _swap(
    token: jax.Array,
    operands: Sequence[np.ndarray],
    val: np.ndarray,
    mask: jax.Array | None,
    *,
    access: _Packed,
    thread: memory.Thread,
    clock=None,
    increment_clock: bool = True,
    source_info=None,
) -> tuple[jax.Array, np.ndarray]:
  """Performs a swap into the buffer `access`'s arguments name (`operands`) from the given device and thread."""
  mesh_location, allocation_key, transforms = access.unpacked(*operands)
  _validate_transforms(transforms)

  if mask is not None:
    assert mask.shape == val.shape

  shared_memory = _get_shared_memory()

  read_write_range = shared_memory.access(allocation_key, transforms)
  ret, (shape, _), clock_ = shared_memory.swap_buffer_content(
      allocation_key,
      read_write_range,
      np.array(val),
      np.array(mask) if mask is not None else None,
      thread,
      increment_clock=increment_clock,
      logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info),
  )
  clock = clock if clock is not None else clock_

  if ret is None:
    if mask is None:
      raise ValueError(
          f"Out-of-bounds swap of {allocation_key}:"
          f" swapping [{read_write_range}] but buffer has shape"
          f" {shape} ."
      )
    else:
      # TODO(jburnim): Include indices of out-of-bounds locations where mask
      # is True.
      raise ValueError(
          f"Out-of-bounds masked swap of {allocation_key}: swapping"
          f" [{read_write_range}] but buffer has shape {shape} . "
      )

  if shared_memory.detect_races:
    assert clock is not None
    # TODO(paulbib): Only the write half of the swap is registered with race
    # detection. This is important for RefUnions: since writes are lowered to
    # swaps, if we included the read in race-checking, we would constantly be
    # tripping the RefUnion different-view check. If we could distinguish
    # "real" swaps, then we should check the read here for "real" swaps
    get_races().check_write(
        thread,
        clock.generic_clock,
        allocation_key,
        read_write_range,
        source_info=source_info,
    )
  return token, ret


def call_swap(
    *,
    token: jax.Array,
    result_shape_and_dtype,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    transforms,
    val: jax.Array,
    mask: jax.Array | None,
    clock=None,
    source_info=None,
) -> tuple[jax.Array, jax.Array]:
  access = _Packed(
      (mesh_location, allocation_key_as_array, transforms), _decoded_access
  )
  return callback.io_callback_numpy_inputs(
      functools.partial(_swap, access=access, source_info=source_info),
      (TOKEN_SHAPE_DTYPE, result_shape_and_dtype),
      token,
      access.operands(),
      val,
      mask,
      clock=clock,
      thread=thread,
  )


@dataclasses.dataclass(frozen=True)
class ScopedBuffer:
  """A buffer a `run_scoped` allocates (`call_allocate_scope`): its logical
  shape and dtype, its memory space's index, the value every element starts
  at (uninitialized memory's), and, for a `RefUnion`'s member, the position of
  the union's first member among the scope's allocations and its alias group."""
  shape: tuple[int, ...]
  dtype: np.dtype
  memory_space_id: int
  fill: Any
  union: tuple[int, int] | None = None


@dataclasses.dataclass(frozen=True)
class ScopedBarriers:
  """An array of barriers of `shape` a `run_scoped` allocates
  (`call_allocate_scope`), each of `num_arrivals` arrivals: a block's, or a
  cluster's, shared over the cluster's axes `cluster` names (its dimensions and
  which of them are collective)."""
  shape: tuple[int, ...]
  num_arrivals: int
  orders_tensor_core: bool = False
  cluster: tuple[tuple[int, ...], tuple[bool, ...]] | None = None

  @property
  def count(self) -> int:
    return math.prod(self.shape)


ScopedAllocation = ScopedBuffer | ScopedBarriers


def _num_keys(allocations: Sequence[ScopedAllocation]) -> int:
  return sum(
      a.count if isinstance(a, ScopedBarriers) else 1 for a in allocations
  )


@fail_on_exception
def _allocate_scope(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    *,
    allocations: tuple[ScopedAllocation, ...],
    collective: bool,
    ref_count: int,
    cluster_ref_count: int,
    source_info: source_info_util.SourceInfo | None = None,
) -> tuple[jax.Array, np.ndarray]:
  """Allocates a `run_scoped`'s buffers and barriers, in their order.

  Each thread makes the same sequence of allocations, so the buffer IDs (and
  with them the keys) of a buffer or barrier its threads share agree, as they
  did when each was its own callback; a `MemorySpace.REGS` buffer, which
  threads may allocate differently, takes its ID from a sequence of its own.

  Returns the allocations' keys, a row a buffer or barrier, in their order.
  """
  shared_memory = _get_shared_memory()
  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)
  regs_id = memory.get_memory_space_idx(mosaic_gpu_core.MemorySpace.REGS)
  smem_id = memory.IDX_BY_GPU_MEMORY_SPACE[mosaic_gpu_core.SMEM]
  keys = []
  for allocation in allocations:
    if isinstance(allocation, ScopedBuffer):
      if allocation.memory_space_id == regs_id:
        buffer_id = shared_memory.get_next_wgmma_accumulator_id(thread)
      else:
        buffer_id = shared_memory.get_next_buffer_id(thread)
      key = HostAllocationKey(
          memory_space_id=allocation.memory_space_id,
          device_id=int(thread.device_id),
          block_id=int(thread.block_id),
          # A buffer the block's threads share is its first thread's.
          thread_id=0 if collective else int(thread.warpgroup_id),
          initial_ref_count=ref_count,
          buffer_id=buffer_id,
      )
      shared_memory.allocate_buffer(
          key,
          ref_count=ref_count,
          value=np.full(allocation.shape, allocation.fill, allocation.dtype),
          logging_info=logging_info,
      )
      keys.append(key.as_np_array)
      if allocation.union is not None:
        first, alias_group_idx = allocation.union
        get_races().tag_ref_union_member(
            key, HostAllocationKey.from_array(keys[first]), alias_group_idx
        )
      continue
    for _ in range(allocation.count):
      # Barriers advance the buffer IDs as buffers do.
      buffer_id = shared_memory.get_next_buffer_id(thread)
      if allocation.cluster is None:
        # A block's barrier is shared by its threads.
        key = HostAllocationKey(
            memory_space_id=smem_id,
            device_id=int(thread.device_id),
            block_id=int(thread.block_id),
            thread_id=0,
            initial_ref_count=ref_count,
            buffer_id=buffer_id,
        )
        shared_memory.allocate_barrier(
            key,
            thread,
            ref_count=ref_count,
            num_arrivals=allocation.num_arrivals,
            orders_tensor_core=allocation.orders_tensor_core,
            logging_info=logging_info,
        )
      else:
        # A cluster barrier is shared by the cluster's threads. Its key names
        # SMEM, where each of the blocks' barriers it is made of lives on a GPU.
        axes_dims, is_axis_collective = allocation.cluster
        key = HostAllocationKey(
            memory_space_id=smem_id,
            device_id=int(thread.device_id),
            block_id=0,
            thread_id=0,
            initial_ref_count=cluster_ref_count,
            buffer_id=buffer_id,
        )
        shared_memory.allocate_cluster_barrier(
            key,
            thread,
            axes_dims=axes_dims,
            is_axis_collective=is_axis_collective,
            ref_count=cluster_ref_count,
            num_arrivals=allocation.num_arrivals,
            logging_info=logging_info,
        )
      keys.append(key.as_np_array)
  return token, np.array(keys, dtype=np.int32).reshape(
      len(keys), *HostAllocationKey.shape_and_dtype().shape
  )


def call_allocate_scope(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocations: Sequence[ScopedAllocation],
    collective: bool,
    ref_count: int,
    cluster_ref_count: int,
    source_info: source_info_util.SourceInfo | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Allocates a `run_scoped`'s buffers and barriers in one callback.

  Returns the token and the allocations' keys, `[n, key size]` (`_num_keys`).
  """
  keys_shape = (
      _num_keys(allocations), *HostAllocationKey.shape_and_dtype().shape
  )
  return callback.io_callback_numpy_inputs(
      functools.partial(
          _allocate_scope,
          allocations=tuple(allocations),
          collective=collective,
          ref_count=ref_count,
          cluster_ref_count=cluster_ref_count,
          source_info=source_info,
      ),
      (TOKEN_SHAPE_DTYPE, jax.ShapeDtypeStruct(keys_shape, jnp.int32)),
      token,
      mesh_location,
      thread,
  )


@fail_on_exception
def _deallocate_scope(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    keys: np.ndarray,
    *,
    allocations: tuple[ScopedAllocation, ...],
    source_info: source_info_util.SourceInfo | None = None,
) -> jax.Array:
  """Releases a `run_scoped`'s buffers and barriers (`_allocate_scope`'s), in
  their order: each buffer's reference count drops, and the buffer goes once
  no thread holds it."""
  # TODO(paulbib): Add race-check validation on deallocation, i.e.: make sure
  # there are no outstanding async copies from or to the deallocated buffer.
  shared_memory = _get_shared_memory()
  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)
  rows = iter(keys)
  for allocation in allocations:
    if isinstance(allocation, ScopedBuffer):
      shared_memory.deallocate_buffer(
          HostAllocationKey.from_array(next(rows)), logging_info=logging_info
      )
      continue
    release = (
        shared_memory.deallocate_barrier
        if allocation.cluster is None
        else shared_memory.deallocate_cluster_barrier
    )
    for _ in range(allocation.count):
      release(
          HostAllocationKey.from_array(next(rows)),
          thread,
          logging_info=logging_info,
      )
  return token


def call_deallocate_scope(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    keys: jax.Array,
    allocations: Sequence[ScopedAllocation],
    source_info: source_info_util.SourceInfo | None = None,
) -> jax.Array:
  """Releases a `run_scoped`'s allocations (`call_allocate_scope`'s) in one
  callback."""
  return callback.io_callback_numpy_inputs(
      functools.partial(
          _deallocate_scope,
          allocations=tuple(allocations),
          source_info=source_info,
      ),
      TOKEN_SHAPE_DTYPE,
      token,
      mesh_location,
      thread,
      keys,
  )


@fail_on_exception
def _barrier_wait(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    phase: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
):
  barrier_key = HostAllocationKey.from_array(allocation_key_as_array)
  del allocation_key_as_array

  shared_memory = _get_shared_memory()

  barrier, _ = shared_memory.get_barrier_and_increment_clock(
      barrier_key, thread,
  )
  barrier.wait(
      thread,
      logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info),
      phase=None if int(phase) < 0 else int(phase),
  )
  return token


# Note that this callback is also used for waiting on cluster barriers.
def call_barrier_wait(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
    phase: jax.Array | None = None,
):
  """Waits at a barrier; at `phase` where given (`barrier_wait`'s)."""
  return callback.io_callback_numpy_inputs(
      functools.partial(_barrier_wait, source_info=source_info),
      TOKEN_SHAPE_DTYPE,
      token,
      mesh_location,
      thread,
      allocation_key_as_array,
      jnp.int32(-1) if phase is None else jnp.asarray(phase, jnp.int32),
  )


@fail_on_exception
def _barrier_arrive(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
):
  barrier_key = HostAllocationKey.from_array(allocation_key_as_array)
  del allocation_key_as_array

  shared_memory = _get_shared_memory()

  barrier, clock = shared_memory.get_barrier_and_increment_clock(
      barrier_key, thread
  )
  if isinstance(barrier, memory.ClusterBarrier):
    barrier.arrive(
        mesh_location=mesh_location,
        thread=thread,
        clock=clock,
        logging_info=memory.GPULoggingInfo(mesh_location, thread, source_info),
    )
  elif isinstance(barrier, memory.Barrier):
    barrier.arrive(
        thread,
        clock,
        memory.GPULoggingInfo(mesh_location, thread, source_info),
    )
  else:
    raise ValueError(f"Unsupported barrier type: {type(barrier)}")
  return token


# Note that this callback is also used for arriving at cluster barriers.
def call_barrier_arrive(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    allocation_key_as_array: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
):
  return callback.io_callback_numpy_inputs(
      functools.partial(_barrier_arrive, source_info=source_info),
      TOKEN_SHAPE_DTYPE,
      token,
      mesh_location,
      thread,
      allocation_key_as_array,
  )


@fail_on_exception
def _named_barrier(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    barrier_id: jax.Array,
    *,
    num_threads: int,
    sync: bool,
    source_info: source_info_util.SourceInfo | None = None,
):
  """`bar.arrive` on barrier `barrier_id`, or `bar.sync` if `sync`.

  `num_threads` CUDA threads take part, i.e. `num_threads / 128`
  warpgroups. We count arrivals in units of warpgroups.
  """

  if isinstance(thread, memory.Warp):
    raise NotImplementedError(
        "Named barriers are not yet supported for Warp threads."
    )
  if num_threads % gpu_primitives.WARPGROUP_SIZE != 0:
    raise NotImplementedError(
        f"Named barrier over {num_threads} threads, which is not a whole number"
        " of warpgroups."
    )
  shared_memory = _get_shared_memory()
  barrier = shared_memory.named_barrier(
      thread, int(barrier_id), num_threads // gpu_primitives.WARPGROUP_SIZE
  )
  clock = shared_memory.incr_clock(thread) if shared_memory.detect_races else None
  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)
  barrier.arrive(thread, clock, logging_info)
  if sync:
    barrier.wait(thread, logging_info)
  return token


def call_named_barrier(
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    barrier_id: jax.Array | int,
    *,
    num_threads: int,
    sync: bool,
    source_info: source_info_util.SourceInfo | None = None,
):
  return callback.io_callback_numpy_inputs(
      functools.partial(
          _named_barrier,
          num_threads=num_threads,
          sync=sync,
          source_info=source_info,
      ),
      TOKEN_SHAPE_DTYPE,
      token,
      mesh_location,
      thread,
      jnp.asarray(barrier_id, jnp.int32),
  )


@fail_on_exception
def _assert_no_barriers_allocated(token, device: memory.Device):
  _get_shared_memory().assert_no_barriers_allocated(device)
  return token


def call_assert_no_barriers_allocated(token, device: memory.Device):
  return callback.io_callback_numpy_inputs(
      _assert_no_barriers_allocated, TOKEN_SHAPE_DTYPE, token, device
  )


def _pad_to_requested(
    val: np.ndarray | None, requested: tuple[int, ...], dtype, fill_value
) -> np.ndarray:
  padded = np.full(requested, fill_value, dtype=dtype)
  if val is not None:
    padded[tuple(slice(s) for s in val.shape)] = val
  return padded


def _clip_store_to_shape(
    access: interpret_utils.Access, val: np.ndarray, shape: tuple[int, ...]
) -> tuple[interpret_utils.Access, np.ndarray] | None:
  """Restricts a store of `val` at `access` to the part inside `shape`."""
  if access.permutation is not None:
    raise NotImplementedError("Transposed TMA destination not supported.")
  clipped = interpret_utils.clip_range_to_shape(access.range, shape)
  if clipped is None:
    return None
  access = interpret_utils.Access(clipped)
  return access, val[tuple(slice(s) for s in access.shape)]


class AsyncCopyTask:
  """
  An async task representing a TMA memory copy.

  Logically, this function is not running on any main thread but on a special
  ephemeral TMA thread, so the implementation and callbacks should not touch
  any main thread's VC.

  The implementation and callbacks are not re-entrant and not idempotent, so they
  must only be called once. There are no dynamic safety checks to verify this.
  """

  # The logical and physical location of the thread that initiated the task
  mesh_location: memory.MeshLocation
  thread: memory.Thread

  # The pseudo-thread being used to execute the memory transfer.
  tma_thread_id: int

  # Allocation key and access for the source buffer.
  src_allocation_key: HostAllocationKey
  src_access: interpret_utils.Access

  # Allocation key and access for the destination buffer.
  dst_allocation_key: HostAllocationKey
  dst_access: interpret_utils.Access

  source_info: source_info_util.SourceInfo | None = None

  logging_info: memory.GPULoggingInfo | None = None

  data: np.ndarray | None = None

  # Value to pad reads with, or None if they must stay in bounds.
  out_of_bounds_source_fill: Any = None

  # Whether writing out-out-of-bounds is clipped or is an error.
  clips_out_of_bounds_destination: bool = False

  def __init__(self,
      mesh_location: memory.MeshLocation,
      thread: memory.Thread,
      src_allocation_key: HostAllocationKey,
      src_access: interpret_utils.Access,
      dst_allocation_key: HostAllocationKey,
      dst_access: interpret_utils.Access,
      source_info: source_info_util.SourceInfo | None = None,
  ):
    self.mesh_location = mesh_location
    self.thread = thread
    self.src_allocation_key = src_allocation_key
    self.src_access = src_access
    self.dst_allocation_key = dst_allocation_key
    self.dst_access = dst_access
    self.source_info = source_info
    self.logging_info = memory.GPULoggingInfo(
        mesh_location, thread, source_info
    )

  def __call__(self, tma_thread_id: int):
    shared_memory = _get_shared_memory()

    self.pre_read(tma_thread_id, shared_memory)

    val, (_, src_dtype), _ = shared_memory.get_buffer_content(
        self.src_allocation_key,
        self.src_access,
        self.thread,
        logging_info=self.logging_info,
    )
    if val is None or val.shape != self.src_access.shape:
      # The source window indexed out of bounds.
      if self.out_of_bounds_source_fill is None:
        raise IndexError(
            f"Out-of-bounds copy from {self.src_allocation_key} to"
            f" {self.dst_allocation_key}: copying [{self.src_access}] to"
            f" [{self.dst_access}]."
        )
      val = _pad_to_requested(
          val, self.src_access.shape, src_dtype, self.out_of_bounds_source_fill
      )

    self.post_read(tma_thread_id, shared_memory)

    store = (self.dst_access, val)
    if self.clips_out_of_bounds_destination:
      store = _clip_store_to_shape(
          self.dst_access,
          val,
          tuple(shared_memory.buffer_shape_and_dtype(self.dst_allocation_key).shape),
      )
    # If the out-of-bounds is an error, it will be reported by store_buffer_content.
    if store is not None:
      shared_memory.store_buffer_content(
          self.dst_allocation_key,
          *store,
          self.thread,
          logging_info=self.logging_info,
      )

    self.post_write(tma_thread_id, shared_memory)

  def pre_read(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    pass

  def post_read(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    pass

  def post_write(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    pass


class AsyncCopyGmemToSmemTask(AsyncCopyTask):
  """An async task representing a GMEM -> SMEM TMA memory copy."""

  VectorClock = memory.GPUSharedMemory.VectorClock

  # TODO(paulbib):support more than just the default of `OOBFillMode.ZEROS`.
  out_of_bounds_source_fill = 0

  barrier: memory.Barrier
  clock: VectorClock | None = None

  def __init__(
      self,
        mesh_location: memory.MeshLocation,
        thread: memory.Thread,
        src_allocation_key: HostAllocationKey,
        src_access: interpret_utils.Access,
        dst_allocation_key: HostAllocationKey,
        dst_access: interpret_utils.Access,
        barrier_allocation_key: HostAllocationKey,
        source_info: source_info_util.SourceInfo | None,
        clock: VectorClock | None = None,
  ):
    super().__init__(
        mesh_location=mesh_location,
        thread=thread,
        src_allocation_key=src_allocation_key,
        src_access=src_access,
        dst_allocation_key=dst_allocation_key,
        dst_access=dst_access,
        source_info=source_info)
    shared_memory = _get_shared_memory()
    self.barrier = shared_memory.get_barrier(barrier_allocation_key)
    self.clock = clock

  def pre_read(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    # TODO(paulbib): GMEM updates are only visible to the async proxy (TMA)
    # after a device-level proxy fence. However, no such functionality
    # is exposed in Pallas. When it is, we should use a `commit_gmem` clock here
    if shared_memory.detect_races:
      assert self.clock is not None
      self.clock.inc(tma_thread_id)
      get_races().check_read(
          self.thread,
          self.clock.generic_clock.copy(),
          self.src_allocation_key,
          self.src_access,
          source_info=self.source_info,
      )

  def post_read(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    if shared_memory.detect_races:
      assert self.clock is not None
      self.clock.inc(tma_thread_id)

      # The generic proxy's writes are ordered before the copy's by a proxy
      # fence (`commit_smem`), its reads by the thread's synchronization alone:
      # a ring's slot refilled once its readers arrive at its barrier, as
      # Pallas's warp-specialized pipeline releases a slot.
      get_races().check_write(
          self.thread,
          self.clock.async_smem_clock.copy(),
          self.dst_allocation_key,
          self.dst_access,
          source_info=self.source_info,
          reads_clock=self.clock.generic_clock.copy(),
      )

  def post_write(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    self.barrier.arrive(
        self.thread,
        self.clock.copy() if self.clock is not None else None,
        self.logging_info,
    )


class AsyncCopySmemToGmemTask(AsyncCopyTask):
  """An async task representing a SMEM -> GMEM TMA memory copy."""

  VectorClock = memory.GPUSharedMemory.VectorClock

  # A TMA store drops out-of-bounds writes.
  clips_out_of_bounds_destination = True

  clock: VectorClock | None = None
  read_clock: VectorClock | None = None
  write_clock: VectorClock | None = None

  def __init__(
      self,
      mesh_location: memory.MeshLocation,
      thread: memory.Thread,
      src_allocation_key: HostAllocationKey,
      src_access: interpret_utils.Access,
      dst_allocation_key: HostAllocationKey,
      dst_access: interpret_utils.Access,
      source_info: source_info_util.SourceInfo | None,
      clock: VectorClock | None = None,
  ):
    super().__init__(
        mesh_location=mesh_location,
        thread=thread,
        src_allocation_key=src_allocation_key,
        src_access=src_access,
        dst_allocation_key=dst_allocation_key,
        dst_access=dst_access,
        source_info=source_info)
    self.clock = clock

  def pre_read(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    if shared_memory.detect_races:
      assert self.clock is not None
      self.clock.inc(tma_thread_id)
      self.read_clock = self.clock.copy()
      get_races().check_read(
          self.thread,
          self.clock.async_smem_clock.copy(),
          self.src_allocation_key,
          self.src_access,
          source_info=self.source_info,
      )

  def post_read(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    if shared_memory.detect_races:
      assert self.clock is not None
      self.clock.inc(tma_thread_id)
      self.write_clock = self.clock.copy()
      get_races().check_write(
          self.thread,
          self.clock.async_smem_clock.copy(),
          self.dst_allocation_key,
          self.dst_access,
          source_info=self.source_info,
      )

  def post_write(self, tma_thread_id: int, shared_memory: memory.GPUSharedMemory):
    if shared_memory.detect_races:
      assert self.read_clock is not None
      assert self.write_clock is not None
      shared_memory.add_copy_smem_to_gmem_clocks(
          self.thread,
          self.read_clock,
          self.write_clock,
      )


@fail_on_exception
def wgmma(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    acc_allocation_key_as_array: jax.Array,
    acc_transforms: tuple[Any, ...],
    a_allocation_key_as_array: jax.Array,
    a_transforms: tuple[Any, ...],
    b_allocation_key_as_array: jax.Array,
    b_transforms: tuple[Any, ...],
    a_is_value: bool = False,
    source_info: source_info_util.SourceInfo | None = None,
):
  """WGMMA (Hopper only). If `a_is_value`, the A operand is the registers'
  contents themselves rather than a ref's allocation key."""
  # TODO(jburnim): Vector clocks.
  # TODO(jburnim): Async wgmma.

  acc_allocation_key = HostAllocationKey.from_array(acc_allocation_key_as_array)
  b_allocation_key = HostAllocationKey.from_array(b_allocation_key_as_array)
  b_transforms = jax.tree.map(int, b_transforms)
  acc_transforms = jax.tree.map(int, acc_transforms)

  shared_memory = _get_shared_memory()

  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)
  # This is necessary because the input can be a value or a ref.
  if a_is_value:
    a = np.asarray(a_allocation_key_as_array)
  else:
    a_allocation_key = HostAllocationKey.from_array(a_allocation_key_as_array)
    a_transforms = jax.tree.map(int, a_transforms)
    a, _, _ = shared_memory.get_buffer_content(
        a_allocation_key,
        shared_memory.access(a_allocation_key, a_transforms),
        thread,
        logging_info=logging_info,
    )
  b, _, _ = shared_memory.get_buffer_content(
      b_allocation_key,
      shared_memory.access(b_allocation_key, b_transforms),
      thread,
      logging_info=logging_info,
  )
  assert a is not None
  assert b is not None
  acc_range = shared_memory.access(acc_allocation_key, acc_transforms)
  acc, _, _ = shared_memory.get_buffer_content(
      acc_allocation_key,
      acc_range,
      thread,
      logging_info=logging_info,
  )
  assert acc is not None

  res = acc + np.matmul(a, b, dtype=acc.dtype)

  shared_memory.store_buffer_content(
      acc_allocation_key,
      acc_range,
      res,
      thread,
      logging_info=logging_info,
  )

  return token


@fail_on_exception
def wgmma_accumulator_deref(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    acc_allocation_key_as_array: jax.Array,
    wait_n: int | None,
    source_info: source_info_util.SourceInfo | None = None,
):
  # TODO(jburnim): wait_n for async wgmma.
  del wait_n

  acc_allocation_key = HostAllocationKey.from_array(acc_allocation_key_as_array)

  shared_memory = _get_shared_memory()

  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)
  acc, _, _ = shared_memory.get_buffer_content(
      acc_allocation_key,
      shared_memory.access(acc_allocation_key, ()),
      thread,
      logging_info=logging_info,
  )
  return token, acc


@fail_on_exception
def copy_smem_to_gmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Warpgroup,
    src_allocation_key_as_array: jax.Array,
    src_transforms: tuple[Any, ...],
    dst_allocation_key_as_array: jax.Array,
    dst_transforms: tuple[Any, ...],
    predicate: jax.Array | None,
    source_info: source_info_util.SourceInfo,
    commit_group: bool,
    reduction_op: mgpu.TMAReductionOp,
):
  # TODO(jburnim,paulbib): Implement commit_group.
  del commit_group
  src_allocation_key = HostAllocationKey.from_array(src_allocation_key_as_array)
  src_transforms = jax.tree.map(int, src_transforms)
  dst_allocation_key = HostAllocationKey.from_array(dst_allocation_key_as_array)
  dst_transforms = jax.tree.map(int, dst_transforms)

  if predicate is not None:
    raise NotImplementedError("predicate not supported")
  if reduction_op is not None:
    raise NotImplementedError("reduction_op not supported")

  clock = None

  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    clock = shared_memory.incr_clock(thread)

  task = AsyncCopySmemToGmemTask(
      mesh_location=mesh_location,
      thread=thread,
      src_allocation_key=src_allocation_key,
      src_access=shared_memory.access(src_allocation_key, src_transforms),
      dst_allocation_key=dst_allocation_key,
      dst_access=shared_memory.access(dst_allocation_key, dst_transforms),
      source_info=source_info,
      clock=clock,
  )

  shared_memory = _get_shared_memory()
  shared_memory.execute_async_task(task)

  return token


@fail_on_exception
def wait_smem_to_gmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    n: int,
    wait_read_only: bool,
    source_info: source_info_util.SourceInfo | None = None,
):
  del source_info, mesh_location
  shared_memory = _get_shared_memory()
  shared_memory.wait_smem_to_gmem(thread, n, wait_read_only)
  return token


@fail_on_exception
def copy_gmem_to_smem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Warpgroup,
    src_allocation_key_as_array: jax.Array,
    src_transforms: tuple[Any, ...],
    dst_allocation_key_as_array: jax.Array,
    dst_transforms: tuple[Any, ...],
    barrier_allocation_key_as_array: jax.Array,
    source_info: source_info_util.SourceInfo | None = None,
):
  src_transforms = jax.tree.map(int, src_transforms)
  src_allocation_key = HostAllocationKey.from_array(src_allocation_key_as_array)
  dst_transforms = jax.tree.map(int, dst_transforms)
  dst_allocation_key = HostAllocationKey.from_array(dst_allocation_key_as_array)
  barrier_allocation_key = HostAllocationKey.from_array(
      barrier_allocation_key_as_array
  )

  clock = None

  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    clock = shared_memory.incr_clock(thread)

  transfer = AsyncCopyGmemToSmemTask(
      mesh_location=mesh_location,
      thread=thread,
      src_allocation_key=src_allocation_key,
      src_access=shared_memory.access(src_allocation_key, src_transforms),
      dst_allocation_key=dst_allocation_key,
      dst_access=shared_memory.access(dst_allocation_key, dst_transforms),
      barrier_allocation_key=barrier_allocation_key,
      source_info=source_info,
      clock=clock,
  )

  shared_memory = _get_shared_memory()
  shared_memory.execute_async_task(transfer)

  return token


@fail_on_exception
def commit_smem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    source_info: source_info_util.SourceInfo | None = None,
):
  del mesh_location, source_info
  shared_memory = _get_shared_memory()
  shared_memory.commit_smem(thread)

  return token


def _tcgen05_tf32(a: np.ndarray, b: np.ndarray, acc: np.ndarray | None) -> np.ndarray:
  """Interpret dense TF32 with the B200 25-fraction-bit accumulation window.

  Each K=8 instruction aligns the unnormalized products AND incoming FP32 C,
  truncates each magnitude, sums the signed units and rounds once toward zero.
  See SF Tensor, tcgen05-model, MODEL.md section 3 (d96b821). PTX does not
  specify these rounding details; this is not a model of other MMA kinds.
  """
  def fields(words, fraction_bits):
    sign = (words >> 31) != 0
    biased = ((words >> 23) & 255).astype(np.int32)
    # TF32 inputs truncate before classification, including NaN payloads.
    frac = (words & 0x7fffff) >> (23 - fraction_bits)
    mant = np.where(biased == 0, frac, frac | (1 << fraction_bits))
    return sign, np.maximum(biased, 1) - 127, mant.astype(np.int32), biased == 255

  a_sign, a_exp, a_mant, a_special = fields(a.view(np.uint32), 10)
  b_sign, b_exp, b_mant, b_special = fields(b.view(np.uint32), 10)
  rows, depth = a.shape
  result = np.empty((rows, b.shape[1]), dtype=np.uint32)
  # Bound scratch to one instruction tile, not a temporary of shape M x K x N.
  for row in range(0, rows, 64):
    m = slice(row, row + 64)
    for col in range(0, b.shape[1], 64):
      n = slice(col, col + 64)
      c = result[m, n]
      if acc is None:
        c.fill(0)
      else:
        c[...] = acc[m, n].view(np.uint32)
      for k in range(0, depth, 8):
        step = slice(k, k + 8)
        sa, sb = a_sign[m, step, None], b_sign[None, step, n]
        ma, mb = a_mant[m, step, None], b_mant[None, step, n]
        exp = a_exp[m, step, None] + b_exp[None, step, n]
        sc, ec, mc, special_c = fields(c, 23)
        prod = ma * mb
        window = np.maximum(-133, np.maximum(
            np.max(np.where(prod != 0, exp, -1024), axis=1),
            np.where(mc != 0, ec, -1024)))
        negative = sa != sb
        units = (prod << 5) >> np.minimum(window[:, None, :] - exp, 31).clip(0)
        c_units = (mc << 2) >> np.minimum(window - ec, 31).clip(0)
        # Each product is strictly below four times 2^25 units, C below twice
        # that quantum; even the sum of all absolute values fits int32.
        total = np.where(negative, -units, units).sum(axis=1, dtype=np.int32)
        total += np.where(sc, -c_units, c_units)
        magnitude = np.abs(total)
        # frexp of an exactly representable integer only locates its top bit.
        top = np.frexp(magnitude.astype(np.float64))[1] - 1 + window - 25
        drop = np.maximum(top - 23, -149) - (window - 25)
        sig = (magnitude >> np.clip(drop, 0, 31)) << np.clip(-drop, 0, 23)
        finite = ((np.clip(top + 127, 0, 254) << 23) | (sig & 0x7fffff)).astype(np.uint32)
        c[...] = np.where(sig == 0, 0, np.where(top > 127, 0x7f800000, finite))
        c |= ((total < 0) & (c != 0)).astype(np.uint32) << 31
        spa, spb = a_special[m, step, None], b_special[None, step, n]
        if np.any(spa) or np.any(spb) or np.any(special_c):
          inf = spa | spb
          invalid = ((spa & (ma != 1024)) | (spb & (mb != 1024)) |
                     (spa & (mb == 0)) | (spb & (ma == 0))).any(axis=1)
          invalid |= special_c & (mc != 1 << 23)
          pos = (inf & ~negative).any(axis=1) | (special_c & ~sc)
          neg = (inf & negative).any(axis=1) | (special_c & sc)
          c[pos] = 0x7f800000
          c[neg] = 0xff800000
          c[invalid | (pos & neg)] = 0x7fffffff
  return result.view(np.float32)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TcGen05Mma(memory.PipelineableAsyncTask):
  mesh_location: memory.MeshLocation
  thread: memory.Thread
  acc_key: HostAllocationKey
  acc_access: interpret_utils.Access
  a_key: HostAllocationKey
  a_access: interpret_utils.Access
  b_key: HostAllocationKey
  b_access: interpret_utils.Access
  accumulate: bool
  barrier_key: HostAllocationKey | None = None
  a_scale_key: HostAllocationKey | None = None
  a_scale_transforms: tuple[Any, ...] | None = None
  b_scale_key: HostAllocationKey | None = None
  b_scale_transforms: tuple[Any, ...] | None = None
  a_sparse_metadata_key: HostAllocationKey | None = None
  a_sparse_metadata_transforms: tuple[Any, ...] | None = None
  collective_axis: str | None = None
  source_info: source_info_util.SourceInfo | None = None

  def forms_pipeline(self, parent: memory.PipelineableAsyncTask) -> bool:
    if isinstance(parent, TcGen05Mma):
      # In order to pipeline with another mma, the accumulator window and
      # collective block count must match.
      return (
          parent.acc_key == self.acc_key
          and parent.acc_access == self.acc_access
          and parent.collective_axis == self.collective_axis
      )
    if isinstance(parent, TcGen05Copy):
      return parent.collective_axis == self.collective_axis
    return False

  def __call__(
      self,
      pipeline_clock: memory.GpuClockBundle | None,
      tma_thread_id: int,
  ) -> memory.GpuClockBundle | None:
    # TODO(paulbib): Support sparse metadata.
    assert (self.a_scale_key is None) == (self.b_scale_key is None)
    assert self.a_sparse_metadata_key is None
    assert self.collective_axis is None, "collective_axis not supported yet"

    shared_memory = _get_shared_memory()

    logging_info = memory.GPULoggingInfo(
        self.mesh_location, self.thread, self.source_info
    )
    a, _, _ = shared_memory.get_buffer_content(
        self.a_key,
        self.a_access,
        self.thread,
        logging_info=logging_info,
    )
    b, _, _ = shared_memory.get_buffer_content(
        self.b_key,
        self.b_access,
        self.thread,
        logging_info=logging_info,
    )
    assert a is not None
    assert b is not None

    clock = None
    if shared_memory.detect_races:
      initiating_clock = shared_memory.get_clock(self.thread)
      assert initiating_clock is not None
      if pipeline_clock is not None:
        initiating_clock.update(pipeline_clock)
      initiating_clock.inc(tma_thread_id)
      clock = initiating_clock

      # a can be in either SMEM or TMEM, but b will always be in SMEM.
      a_clock = (
          clock.async_smem_clock
          if self.a_key.memory_space_id
          == memory.IDX_BY_GPU_MEMORY_SPACE[mosaic_gpu_core.MemorySpace.SMEM]
          else clock.generic_clock
      )

      get_races().check_read(
          self.thread,
          a_clock,
          self.a_key,
          self.a_access,
          source_info=self.source_info,
      )
      get_races().check_read(
          self.thread,
          clock.async_smem_clock,
          self.b_key,
          self.b_access,
          source_info=self.source_info,
      )
      # A block-scaled MMA reads its scales (in TMEM) as it reads its
      # operands.
      for key, transforms in ((self.a_scale_key, self.a_scale_transforms),
                              (self.b_scale_key, self.b_scale_transforms)):
        if key is None:
          continue
        get_races().check_read(
            self.thread,
            clock.async_smem_clock
            if key.memory_space_id
            == memory.IDX_BY_GPU_MEMORY_SPACE[mosaic_gpu_core.MemorySpace.SMEM]
            else clock.generic_clock,
            key,
            shared_memory.access(key, transforms or ()),
            source_info=self.source_info,
        )

    acc_range = self.acc_access
    acc_dtype = shared_memory.buffer_shape_and_dtype(self.acc_key).dtype

    if self.a_scale_key is not None and self.b_scale_key is not None:
      # A block-scaled MMA: each operand's values times their blocks' scales
      # (`a_scale` one row of K scales for each of a's M rows, `b_scale` one for
      # each of b's N columns), multiplied exactly in float32.
      scale_contents = []
      for key, transforms in ((self.a_scale_key, self.a_scale_transforms),
                              (self.b_scale_key, self.b_scale_transforms)):
        content, _, _ = shared_memory.get_buffer_content(
            key,
            shared_memory.access(key, transforms or ()),
            self.thread,
            logging_info=logging_info,
        )
        assert content is not None
        scale_contents.append(content)
      a = _scaled(a, scale_contents[0], contracted_axis=1)
      b = _scaled(b, scale_contents[1], contracted_axis=0)

    acc = None
    if self.accumulate:
      acc, _, _ = shared_memory.get_buffer_content(
          self.acc_key,
          acc_range,
          None,
          logging_info=logging_info,
      )
      assert acc is not None
    if (self.a_scale_key is None and a.dtype == b.dtype == np.float32
        and acc_dtype == np.float32):
      res = _tcgen05_tf32(a, b, acc)
    elif acc is not None:
      res = acc + np.matmul(a, b, dtype=acc_dtype)
    else:
      res = np.matmul(a, b, dtype=acc_dtype)

    shared_memory.store_buffer_content(
        self.acc_key,
        acc_range,
        res,
        self.thread,
        increment_clock=False,
        logging_info=logging_info,
    )

    if shared_memory.detect_races:
      assert clock is not None
      # TODO(paulbib): for race-checking, we don't technically need to check
      # the accumulator read, since the subsequent write will catch the race.
      # However, we should still add a `check_read` here since it also is
      # import for checking RefUnion invariants.
      get_races().check_write(
          self.thread,
          clock.generic_clock,
          self.acc_key,
          acc_range,
          source_info=self.source_info,
      )

    if self.barrier_key:
      barrier = shared_memory.get_barrier(self.barrier_key)
      if not isinstance(barrier, memory.Barrier):
        raise ValueError("tcgen05_mma only allows arriving on a Barrier")
      if not barrier.orders_tensor_core:
        raise ValueError(
            "tcgen05_mma only allows arriving on a Barrier that orders tensor"
            " core"
        )
      barrier.arrive(
          thread=self.thread,
          clock=clock,
          logging_info=logging_info,
      )

    return clock.copy() if clock is not None else None


@fail_on_exception
def tcgen05_mma(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    acc_allocation_key_as_array: jax.Array,
    acc_transforms: tuple[Any, ...],
    a_allocation_key_as_array: jax.Array,
    a_transforms: tuple[Any, ...],
    b_allocation_key_as_array: jax.Array,
    b_transforms: tuple[Any, ...],
    accumulate: jax.Array,
    barrier_allocation_key_as_array: jax.Array | None = None,
    a_scale_allocation_key_as_array: jax.Array | None = None,
    a_scale_transforms: tuple[Any, ...] | None = None,
    b_scale_allocation_key_as_array: jax.Array | None = None,
    b_scale_transforms: tuple[Any, ...] | None = None,
    a_sparse_metadata_allocation_key_as_array: jax.Array | None = None,
    a_sparse_metadata_transforms: tuple[Any, ...] | None = None,
    collective_axis: str | None = None,
    source_info: source_info_util.SourceInfo | None = None,
):

  acc_allocation_key = HostAllocationKey.from_array(acc_allocation_key_as_array)
  a_allocation_key = HostAllocationKey.from_array(a_allocation_key_as_array)
  b_allocation_key = HostAllocationKey.from_array(b_allocation_key_as_array)
  def _maybe_key(array: jax.Array | None):
    return HostAllocationKey.from_array(array) if array is not None else None

  a_scale_allocation_key = _maybe_key(a_scale_allocation_key_as_array)
  b_scale_allocation_key = _maybe_key(b_scale_allocation_key_as_array)
  a_sparse_metadata_allocation_key = _maybe_key(
      a_sparse_metadata_allocation_key_as_array
  )

  acc_transforms = jax.tree.map(int, acc_transforms)
  a_transforms = jax.tree.map(int, a_transforms)
  b_transforms = jax.tree.map(int, b_transforms)
  if a_scale_transforms is not None:
    a_scale_transforms = jax.tree.map(int, a_scale_transforms)
  if b_scale_transforms is not None:
    b_scale_transforms = jax.tree.map(int, b_scale_transforms)
  if a_sparse_metadata_transforms is not None:
    a_sparse_metadata_transforms = jax.tree.map(
        int, a_sparse_metadata_transforms
    )
  accumulate: bool = bool(accumulate)  # pyrefly: ignore[redefinition]

  barrier_key = _maybe_key(barrier_allocation_key_as_array)

  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    shared_memory.incr_clock(thread)

  shared_memory.execute_pipelineable_async_task(
      TcGen05Mma(
          mesh_location=mesh_location,
          thread=thread,
          acc_key=acc_allocation_key,
          acc_access=shared_memory.access(acc_allocation_key, acc_transforms),
          a_key=a_allocation_key,
          a_access=shared_memory.access(a_allocation_key, a_transforms),
          b_key=b_allocation_key,
          b_access=shared_memory.access(b_allocation_key, b_transforms),
          accumulate=accumulate,
          barrier_key=barrier_key,
          a_scale_key=a_scale_allocation_key,
          a_scale_transforms=a_scale_transforms,
          b_scale_key=b_scale_allocation_key,
          b_scale_transforms=b_scale_transforms,
          a_sparse_metadata_key=a_sparse_metadata_allocation_key,
          a_sparse_metadata_transforms=a_sparse_metadata_transforms,
          collective_axis=collective_axis,
          source_info=source_info,
      ),
      thread,
  )

  return token


@dataclasses.dataclass(frozen=True, kw_only=True)
class TcGen05Copy(memory.PipelineableAsyncTask):
  mesh_location: memory.MeshLocation
  thread: memory.Thread
  smem_key: HostAllocationKey
  smem_access: interpret_utils.Access
  tmem_key: HostAllocationKey
  tmem_access: interpret_utils.Access
  collective_axis: str | None = None
  source_info: source_info_util.SourceInfo | None = None
  # Whether the copy is `async_copy_scales_to_tmem`'s: block scales laid out
  # in SMEM as `tcgen05.scales_layout` tiles them, (MN / 128, K / 4, 32, 16),
  # land in TMEM as the MMA reads them, one row of K scales per row of MN.
  scales: bool = False

  def forms_pipeline(self, parent: memory.PipelineableAsyncTask) -> bool:
    return False

  def __call__(
      self,
      pipeline_clock: memory.GpuClockBundle | None,
      tma_thread_id: int,
  ) -> memory.GpuClockBundle | None:
    assert (
        self.collective_axis is None
    ), "Collective axis not supported for copy yet"

    shared_memory = _get_shared_memory()

    logging_info = memory.GPULoggingInfo(
        self.mesh_location, self.thread, self.source_info
    )
    smem, _, _ = shared_memory.get_buffer_content(
        self.smem_key,
        self.smem_access,
        self.thread,
        logging_info=logging_info,
    )
    assert smem is not None

    clock = None
    if shared_memory.detect_races:
      initiating_clock = shared_memory.get_clock(self.thread)
      assert initiating_clock is not None
      if pipeline_clock is not None:
        initiating_clock.update(pipeline_clock)
      initiating_clock.inc(tma_thread_id)
      clock = initiating_clock

      get_races().check_read(
          self.thread,
          clock.async_smem_clock,
          self.smem_key,
          self.smem_access,
          source_info=self.source_info,
      )

    tmem_range = self.tmem_access
    if self.scales:
      smem = _untiled_scales(smem)

    shared_memory.store_buffer_content(
        self.tmem_key,
        tmem_range,
        smem,
        self.thread,
        increment_clock=False,
        logging_info=logging_info,
    )

    if shared_memory.detect_races:
      assert clock is not None
      get_races().check_write(
          self.thread,
          clock.generic_clock,
          self.tmem_key,
          tmem_range,
          source_info=self.source_info,
      )

    return clock.copy() if clock is not None else None


@fail_on_exception
def async_copy_smem_to_tmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    smem_allocation_key_as_array: jax.Array,
    smem_transforms: tuple[Any, ...],
    tmem_allocation_key_as_array: jax.Array,
    tmem_transforms: tuple[Any, ...],
    collective_axis: str | None = None,
    source_info: source_info_util.SourceInfo | None = None,
    scales: bool = False,
):
  smem_allocation_key = HostAllocationKey.from_array(
      smem_allocation_key_as_array
  )
  tmem_allocation_key = HostAllocationKey.from_array(
      tmem_allocation_key_as_array
  )
  smem_transforms = jax.tree.map(int, smem_transforms)
  tmem_transforms = jax.tree.map(int, tmem_transforms)

  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    shared_memory.incr_clock(thread)

  shared_memory.execute_pipelineable_async_task(
      TcGen05Copy(
          mesh_location=mesh_location,
          thread=thread,
          smem_key=smem_allocation_key,
          smem_access=shared_memory.access(smem_allocation_key, smem_transforms),
          tmem_key=tmem_allocation_key,
          tmem_access=shared_memory.access(tmem_allocation_key, tmem_transforms),
          collective_axis=collective_axis,
          source_info=source_info,
          scales=scales,
      ),
      thread,
  )
  return token


def _untiled_scales(tiled: np.ndarray) -> np.ndarray:
  """Block scales laid out as `tcgen05.scales_layout` tiles them in SMEM,
  `(MN / 128, K / 4, 32, 16)`, as `(MN, K)`: row `i` of MN and column `j` of K
  at `[i // 128, j // 4, i % 32, (i // 32) % 4 * 4 + j % 4]`."""
  groups, columns, _, _ = tiled.shape
  return (
      tiled.reshape(groups, columns, 32, 4, 4)
      .transpose(0, 3, 2, 1, 4)
      .reshape(groups * 128, columns * 4)
  )


def _scaled(
    operand: np.ndarray, scales: np.ndarray, contracted_axis: int
) -> np.ndarray:
  """`operand` in float32 times its block scales `scales` (one row of K scales
  a row of its other axis, each over `K / scales.shape[1]` of its `K`)."""
  block = operand.shape[contracted_axis] // scales.shape[1]
  expanded = np.repeat(scales.astype(np.float32), block, axis=1)
  if contracted_axis == 0:
    expanded = expanded[: operand.shape[1]].T
  else:
    expanded = expanded[: operand.shape[0]]
  return operand.astype(np.float32) * expanded


@fail_on_exception
def tcgen05_commit_arrive(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    barrier_key_as_array: jax.Array,
    collective_axis: str | None = None,
    source_info: source_info_util.SourceInfo | None = None,
):
  # TODO(paulbib): Support collective_axis.
  del collective_axis
  barrier_key = HostAllocationKey.from_array(barrier_key_as_array)

  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    shared_memory.incr_clock(thread)

  def f(tma_thread_id: int):
    shared_memory = _get_shared_memory()
    barrier = shared_memory.get_barrier(barrier_key)
    if not isinstance(barrier, memory.Barrier):
      raise ValueError(
          "tcgen05_commit_arrive only allows arriving on a Barrier"
      )
    if not barrier.orders_tensor_core:
      raise ValueError(
          "tcgen05_commit_arrive only allows arriving on a Barrier that orders"
          " tensor core"
      )

    clock = None
    if shared_memory.detect_races:
      clock = shared_memory.get_clock(thread)
      completions_clock = shared_memory.get_tcgen05_async_clock(thread)
      assert clock is not None
      if completions_clock is not None:
        clock.update(completions_clock)

    barrier.arrive(
        thread,
        clock,
        memory.GPULoggingInfo(mesh_location, thread, source_info),
    )

  _get_shared_memory().execute_async_task(f)
  return token


@fail_on_exception
def async_store_tmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    dst_allocation_key_as_array: jax.Array,
    dst_transforms: tuple[Any, ...],
    vals: np.ndarray,
    source_info: source_info_util.SourceInfo | None = None,
):
  dst_allocation_key = HostAllocationKey.from_array(dst_allocation_key_as_array)
  dst_transforms = jax.tree.map(int, dst_transforms)
  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)

  def f(tma_thread_id: int):
    shared_memory = _get_shared_memory()
    shared_memory.store_buffer_content(
        dst_allocation_key,
        shared_memory.access(dst_allocation_key, dst_transforms),
        vals,
        thread,
        increment_clock=False,
        logging_info=logging_info,
    )
    if shared_memory.detect_races:
      clock = shared_memory.get_clock(thread)
      assert clock is not None
      clock.inc(tma_thread_id)
      get_races().check_write(
          thread,
          clock.generic_clock,
          dst_allocation_key,
          shared_memory.access(dst_allocation_key, dst_transforms),
          source_info=source_info,
      )
      shared_memory.add_store_tmem_clock(thread, clock)

  _get_shared_memory().execute_async_task(f)

  return token


@fail_on_exception
def async_load_tmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    src_allocation_key_as_array: jax.Array,
    src_transforms: tuple[Any, ...],
    source_info: source_info_util.SourceInfo | None = None,
):
  src_allocation_key = HostAllocationKey.from_array(src_allocation_key_as_array)
  src_transforms = jax.tree.map(int, src_transforms)
  logging_info = memory.GPULoggingInfo(mesh_location, thread, source_info)

  def f(tma_thread_id: int):
    shared_memory = _get_shared_memory()

    val, _, _ = shared_memory.get_buffer_content(
        src_allocation_key,
        shared_memory.access(src_allocation_key, src_transforms),
        None,
        logging_info=logging_info,
    )

    if shared_memory.detect_races:
      clock = shared_memory.get_clock(thread)
      assert clock is not None
      clock.inc(tma_thread_id)
      get_races().check_read(
          thread,
          clock.generic_clock,
          src_allocation_key,
          shared_memory.access(src_allocation_key, src_transforms),
          source_info=source_info,
      )
      shared_memory.add_load_tmem_clock(thread, clock)

    return val

  result = _get_shared_memory().execute_async_task(f)
  return token, result


@fail_on_exception
def commit_tmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    source_info: source_info_util.SourceInfo | None = None,
):
  del mesh_location, source_info
  shared_memory = _get_shared_memory()
  shared_memory.wait_tmem_stores(thread)
  return token


@fail_on_exception
def wait_load_tmem(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
    source_info: source_info_util.SourceInfo | None = None,
):
  del mesh_location, source_info
  shared_memory = _get_shared_memory()
  shared_memory.wait_tmem_loads(thread)
  return token


@fail_on_exception
def sync_warps_with_warpgroup(
    *,
    token: jax.Array,
    warpgroup: memory.Warpgroup,
):
  """Updates the warpgroup's warps' clocks with the warpgroup's clock"""
  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    for i in range(mosaic_gpu_core.WarpMesh._NUM_WARPS_PER_WARPGROUP):
      shared_memory.update_clock(warpgroup, warpgroup.warp(i))
  return token


@fail_on_exception
def sync_warpgroup_with_warps(
    *,
    token: jax.Array,
    warpgroup: memory.Warpgroup,
):
  """Updates the warpgroup's clock with the warpgroup's warps' clocks."""
  shared_memory = _get_shared_memory()
  if shared_memory.detect_races:
    for i in range(mosaic_gpu_core.WarpMesh._NUM_WARPS_PER_WARPGROUP):
      shared_memory.update_clock(warpgroup.warp(i), warpgroup)
  return token


@fail_on_exception
def kernel_thread_finished(
    *,
    token: jax.Array,
    mesh_location: memory.MeshLocation,
    thread: memory.Thread,
):
  del mesh_location
  shared_memory = _get_shared_memory()
  shared_memory.kernel_thread_finished(thread)
  return token


@fail_on_exception
def cluster_finished(
    *,
    token: jax.Array,
    device: memory.Device,
):
  """Called when a cluster of `device` finishes execution of a kernel.

  A device's clusters run one after another, so none of `device`'s code is
  running and its per-cluster state is reset; the other devices of a mesh run
  at once, their state untouched (`reset_per_cluster_state`).
  """
  shared_memory = _get_shared_memory()
  shared_memory.reset_per_cluster_state(device)
  return token
