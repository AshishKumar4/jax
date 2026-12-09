# Copyright 2018 The JAX Authors.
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

# Interface to the compiler

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
import copy
import enum
from functools import partial
import hashlib
import json
import logging
import threading
import time
from typing import Any
import warnings

from jax._src import cache_key as cache_key_lib
from jax._src import compilation_cache
from jax._src import config as config
from jax._src import distributed
from jax._src import lib
from jax._src import monitoring
from jax._src import path as pathlib
from jax._src import profiler
from jax._src import traceback_util
from jax._src import util
from jax._src import xla_bridge as xb
from jax._src.interpreters import mlir
from jax._src.lib import _jax
from jax._src.lib import xla_client as xc
from jax._src.lib.mlir import ir
import numpy as np


class CompilerEffortLevel(enum.Enum):
  """Effort level enumeration for XLA.

  Used to specify the degree to which the XLA compiler should optimize for
  runtime performance or memory fitting, as described in
  https://openxla.org/xla/effort_levels. Higher effort levels will expend
  more compile time but should yield better results in the respective
  dimension.
  """

  UNKNOWN = 0
  O0 = 9
  O1 = 19
  O2 = 29
  O3 = 39

  @classmethod
  def _missing_(cls, value: object) -> CompilerEffortLevel | None:
    return _effort_from_string.get(value)


_effort_from_string: dict[Any, CompilerEffortLevel] = {
    "UNKNOWN": CompilerEffortLevel.UNKNOWN,
    "O0": CompilerEffortLevel.O0,
    "O1": CompilerEffortLevel.O1,
    "O2": CompilerEffortLevel.O2,
    "O3": CompilerEffortLevel.O3,
}
_DISABLE_MOST_OPTIMIZATIONS = config.bool_flag(
    'jax_disable_most_optimizations',
    config.bool_env('JAX_DISABLE_MOST_OPTIMIZATIONS', False),
    'Try not to do much optimization work. This can be useful if the cost of '
    'optimization is greater than that of running a less-optimized program.')

_COMPILER_DETAILED_LOGGING_MIN_OPS = config.int_flag(
    "jax_compiler_detailed_logging_min_ops",
    config.int_env("JAX_COMPILER_DETAILED_LOGGING_MIN_OPS", 10),
    help=(
        'How big should a module be in MLIR operations before JAX enables '
        'detailed compiler logging? The intent of this flag is to suppress '
        'detailed logging for small/uninteresting computations.'
    ),
)

# The special XLA-AutoFDO profile version that indicates that a profile is not
# available and retrieval should not be attempted.
_NO_PROFILE_DONT_RETRIEVE = -1

traceback_util.register_exclusion(__file__)

CompileOptions = xc.CompileOptions

logger = logging.getLogger(__name__)


def _add_disabled_hlo_pass(disabled_passes: str, pass_name: str) -> str:
  """Adds a pass to a comma-separated pass list, preserving existing entries.

  ``DebugOptions.xla_disable_hlo_passes`` may already hold passes the user
  disabled via ``XLA_FLAGS=--xla_disable_hlo_passes=...``; those must not be
  overwritten. Entries are stripped because XLA matches pass names exactly.
  """
  passes = [p.strip() for p in disabled_passes.split(",") if p.strip()]
  if pass_name not in passes:
    passes.append(pass_name)
  return ",".join(passes)


def _get_cross_compile_backend(compile_only_backend):
  """Returns a real backend for cross-compilation via a real client.

  When cross-compiling via a compile-only client, checks if a real backend
  is available for the same platform. If so, returns it so compilation can
  leverage real hardware (e.g., for GPU kernel autotuning).
  """
  platform = compile_only_backend.platform
  try:
    real_backend = xb.get_backend(platform)
  except Exception:
    return None
  # Don't use the real backend if it's also a compile-only client.
  if isinstance(real_backend, _jax.CompileOnlyPyClient):
    return None
  # Don't use real backend if platform version is different, this can lead
  # to timeouts and hangs.
  if real_backend.platform_version != compile_only_backend.platform_version:
    return None

  # b/563485832: Consider if this check should be done for TPU accelerators.
  # NOTE: compare global device_count() only. A compile-only client has no
  # addressable devices, so its local_device_count() is always 0 and comparing
  # it would disable this path unconditionally.
  if real_backend.device_count() != compile_only_backend.device_count():
    return None
  return real_backend


# Will be monkeypatched with the function that gets the XLA-AutoFDO profile
# version. The default (-1) takes care of errors.
# TODO(b/289098047): consider refactoring this interface.
def get_latest_profile_version(backend: xc.Client) -> int:
  del backend
  return -1


def _walk_operations(op, k):
  k -= 1
  if k < 0:
    return k
  for region in op.regions:
    for block in region:
      for child_op in block:
        k = _walk_operations(child_op, k)
        if k < 0:
          return k
  return k


def use_detailed_logging(module: ir.Module) -> bool:
  """Returns 'true' if detailed logging should be enabled for 'module'."""
  bound = _COMPILER_DETAILED_LOGGING_MIN_OPS.value
  return _walk_operations(module.operation, bound) < 0


def log_persistent_cache_hit(module_name: str, cache_key: str) -> None:
  hit_log_priority = (logging.WARNING if config.log_compiles.value
                      else logging.DEBUG)
  logger.log(hit_log_priority, "Persistent compilation cache hit for '%s' with key %r",
             module_name, cache_key)


def log_persistent_cache_miss(module_name: str, cache_key: str) -> None:
  miss_log_priority = (logging.WARNING
                        if config.explain_cache_misses.value
                        and compilation_cache.is_persistent_cache_enabled()
                        else logging.DEBUG)
  # all caps to match the tracing cache "TRACING CACHE MISS"
  logger.log(miss_log_priority, "PERSISTENT COMPILATION CACHE MISS for '%s' with key %r",
             module_name, cache_key)


def get_compile_options(
    num_replicas: int,
    num_partitions: int,
    device_assignment=None,
    env_options_overrides: dict[str, Any] | None = None,
    fdo_profile: bytes | None = None,
    detailed_logging: bool = True,
    backend: xc.Client | None = None,
) -> xc.CompileOptions:
  """Returns the compile options to use, as derived from flag values.

  Args:
    num_replicas: Number of replicas for which to compile.
    num_partitions: Number of partitions for which to compile.
    device_assignment: Optional DeviceList or ndarray of jax devices indicating
      the assignment of logical replicas to physical devices (default inherited
      from xla_client.CompileOptions). Must be consistent with `num_replicas`
      and `num_partitions`.
    env_options_overrides: dict of additional options parsed by the compiler
    fdo_profile: Optional profile for feedback-directed optimization passed to
      XLA.
    detailed_logging: Is this an "interesting" computation about which XLA would
      be wise to log compilation information?
    backend: the client, if available.
  """
  compile_options = xc.CompileOptions()
  compile_options.num_replicas = num_replicas
  compile_options.num_partitions = num_partitions
  build_options = compile_options.executable_build_options
  build_options.use_spmd_partitioning = True
  build_options.use_shardy_partitioner = True
  if fdo_profile is not None:
    build_options.fdo_profile = fdo_profile
  if device_assignment is not None:
    logger.debug(
        'get_compile_options: num_replicas=%s num_partitions=%s device_assignment=%s',
        num_replicas, num_partitions, device_assignment)
    if isinstance(device_assignment, xc.DeviceList):
      if len(device_assignment) != num_replicas * num_partitions:
        raise ValueError(
            f'device_assignment length ({len(device_assignment)}) does not'
            f' match num_replicas ({num_replicas}) * num_partitions'
            f' ({num_partitions}).'
        )
      if lib.jaxlib_extension_version >= 526:
        device_assignment = xc.DeviceAssignment.create(
            device_assignment, num_replicas, num_partitions
        )
      else:
        device_assignment = xc.DeviceAssignment.create(
            np.fromiter(
                (d.id for d in device_assignment),
                dtype=np.int32,
                count=len(device_assignment),
            ).reshape((num_replicas, num_partitions))
        )
    else:
      device_assignment = np.array(device_assignment)

      # Allow 1D device assignment if num_partitions is 1.
      if (device_assignment.ndim == 1) and (num_partitions == 1):
        device_assignment = device_assignment[:, None]

      if num_replicas != device_assignment.shape[0]:
        msg = 'device_assignment does not match num_replicas: {} vs {}.'
        raise ValueError(msg.format(device_assignment, num_replicas))

      if num_partitions != device_assignment.shape[1]:
        msg = 'device_assignment does not match num_partitions: {} vs {}.'
        raise ValueError(msg.format(device_assignment, num_partitions))

      if device_assignment.dtype == object:
        device_assignment = np.vectorize(lambda d: d.id, otypes=[int])(
            device_assignment)
      device_assignment = xc.DeviceAssignment.create(device_assignment)
    assert device_assignment.replica_count() == num_replicas
    assert device_assignment.computation_count() == num_partitions
    compile_options.device_assignment = device_assignment

  build_options.optimization_level = CompilerEffortLevel(
      config.optimization_level.value
  ).value
  build_options.memory_fitting_level = CompilerEffortLevel(
      config.memory_fitting_level.value
  ).value

  if env_options_overrides is not None:
    # Some overrides are passed directly on compile_options or build_options.
    overrides_on_compile_options = ["individually_defined_output_indices"]
    overrides_on_build_options = ["optimization_level", "memory_fitting_level"]

    env_options_overrides = dict(env_options_overrides)
    for name in overrides_on_compile_options:
      if name in env_options_overrides:
        setattr(compile_options, name, env_options_overrides.pop(name))
    for name in overrides_on_build_options:
      if name in env_options_overrides:
        setattr(
            build_options,
            name,
            CompilerEffortLevel(env_options_overrides.pop(name)).value,
        )
    compile_options.env_option_overrides = list(env_options_overrides.items())

  debug_options = compile_options.executable_build_options.debug_options
  if not config.cpu_flush_subnormals.value:
    if lib.jaxlib_extension_version < 529 or lib.xla_version < 92:
      raise RuntimeError(
          "jax_cpu_flush_subnormals=False requires jaxlib_extension_version >="
          f" 529 and xla_version >= 92 (got {lib.jaxlib_extension_version} and"
          f" {lib.xla_version})."
      )
    debug_options.xla_cpu_ftz = False
  if lib.cuda_path is not None:
    debug_options.xla_gpu_cuda_data_dir = lib.cuda_path

  if _DISABLE_MOST_OPTIMIZATIONS.value:
    debug_options.xla_backend_optimization_level = 0
    debug_options.xla_llvm_disable_expensive_passes = True
    debug_options.xla_test_all_input_layouts = False

  if not config.enable_remat_opt_pass.value:
    debug_options.xla_disable_hlo_passes = _add_disabled_hlo_pass(
        debug_options.xla_disable_hlo_passes, "rematerialization")

  # XLA-AutoFDO profile version: precedence order is:
  # 1. Whatever --jax_xla_profile_version is set to.
  # 2. If --jax_xla_profile_version is not set (i.e., 0), call the function
  #    set in get_latest_profile_version and use the return value if non-zero.
  #    If the function returns 0, set -1; this is an error.
  # -1 indicates that no attempt should be made to retrieve the latest profile
  # later on.
  jax_xla_profile_version = config.jax_xla_profile_version.value
  if jax_xla_profile_version > 0:
    compile_options.profile_version = jax_xla_profile_version
    logger.debug("get_compile_options XLA-AutoFDO profile: " +
                 "using JAX XLA profile version %d from flag",
                 jax_xla_profile_version)
  else:
    compile_options.profile_version = _NO_PROFILE_DONT_RETRIEVE
    if backend is None:
      logger.info("get_compile_options: no backend supplied; "
                   "disabling XLA-AutoFDO profile")
    else:
      fdo_profile_version = get_latest_profile_version(backend)
      if fdo_profile_version != 0:
        compile_options.profile_version = fdo_profile_version
        logger.debug("get_compile_options XLA-AutoFDO profile: " +
                     "using XLA-AutoFDO profile version %d",
                     fdo_profile_version)
      else:
        logger.error("get_compile_options XLA-AutoFDO profile: " +
                     "XLA-AutoFDO profile version is 0; this should not happen")

  debug_options.xla_detailed_logging = detailed_logging

  # If persistent cache is enabled, also enable additional XLA caching features.
  if compilation_cache.is_persistent_cache_enabled():
    # compilation_cache_dir can't be None here, but the type checker is a bit
    # strict.
    path = pathlib.Path(config.compilation_cache_dir.value or "")
    enabled_flags = config.persistent_cache_enable_xla_caches.value or ""

    if enabled_flags == "all" or "xla_gpu_kernel_cache_file" in enabled_flags:
      kernel_cache_path = path / "xla_gpu_kernel_cache_file"
      debug_options.xla_gpu_kernel_cache_file = str(kernel_cache_path)
      logger.debug("Enabling XLA kernel cache at '%s'", kernel_cache_path)

    if enabled_flags == "all" or "xla_gpu_per_fusion_autotune_cache_dir" in enabled_flags:
      autotune_cache_path = path / "xla_gpu_per_fusion_autotune_cache_dir"
      debug_options.xla_gpu_per_fusion_autotune_cache_dir = str(autotune_cache_path)
      logger.debug("Enabling XLA autotuning cache at '%s'", autotune_cache_path)

      # Set caching mode so that only process 0 can write to the cache.
      if distributed.global_state.process_id == 0:
        debug_options.xla_gpu_experimental_autotune_cache_mode = xc.AutotuneCacheMode.UPDATE
      else:
        debug_options.xla_gpu_experimental_autotune_cache_mode = xc.AutotuneCacheMode.READ

  return compile_options


@profiler.annotate_function
def backend_compile_and_load(
    backend: xc.Client,
    module: ir.Module,
    executable_devices: xc.DeviceList,
    options: xc.CompileOptions,
    host_callbacks: Sequence[Any],
) -> xc.LoadedExecutable:
  sym_name = module.operation.attributes['sym_name']
  module_name = ir.StringAttr(sym_name).value

  if (options.executable_build_options.fdo_profile is not None
      and len(options.executable_build_options.fdo_profile)):
    logger.debug(
        "Compiling module %s with FDO profile of length %d",
        module_name,
        len(options.executable_build_options.fdo_profile),
    )

  try:
    # we use a separate function call to ensure that XLA compilation appears
    # separately in Python profiling results
    # TODO(dsuo): Simplify this logic once we delete _jax.CompileOnlyPyClient.
    if isinstance(backend, _jax.CompileOnlyPyClient):
      # When a real backend is available for the same platform, use it for
      # cross-compilation. The real client provides hardware access (e.g.,
      # for GPU kernel autotuning) while the topology specifies the target.
      cross_compile_backend = _get_cross_compile_backend(backend)
      if cross_compile_backend is not None and not host_callbacks:
        cross_compile_topology = xc.get_topology_for_devices(backend.devices())
        return cross_compile_backend.compile(
            module,
            topology=cross_compile_topology,
            compile_options=options,
        )
      if host_callbacks:
        return backend.compile(  # pyrefly: ignore[bad-return]
            module,
            executable_devices=executable_devices,
            compile_options=options,
            host_callbacks=host_callbacks,
        )
      # Some backends don't have `host_callbacks` option yet
      # TODO(sharadmv): remove this fallback when all backends allow `compile`
      # to take in `host_callbacks`
      return backend.compile(  # pyrefly: ignore[bad-return]
          module,
          executable_devices=executable_devices,
          compile_options=options,
      )
    else:
      if host_callbacks:
        return backend.compile_and_load(
            module,
            executable_devices=executable_devices,
            compile_options=options,
            host_callbacks=host_callbacks,
        )
      # Some backends don't have `host_callbacks` option yet
      # TODO(sharadmv): remove this fallback when all backends allow `compile`
      # to take in `host_callbacks`
      return backend.compile_and_load(
          module,
          executable_devices=executable_devices,
          compile_options=options,
      )
  except _jax.JaxRuntimeError as e:
    for error_handler in _XLA_RUNTIME_ERROR_HANDLERS:
      handler_result = error_handler(e)
      if handler_result is not None:
        raise handler_result from e
    raise e


_XLA_RUNTIME_ERROR_HANDLERS = []


def register_xla_runtime_error_handler(
    handler_fn: Callable[[_jax.JaxRuntimeError], Exception | None],
):
  """Registers a custom exception handler for XLA runtime errors.

  Registering a custom handler allows re-raising a more informative exception
  after encountering an XLARuntimeError.

  Args:
    handler_fn: A function which returns a new exception to replace the original
      XLA runtime error, or None if the original error should be propagated.

  Returns:
    A new exception or None.
  """
  _XLA_RUNTIME_ERROR_HANDLERS.append(handler_fn)



def compile_or_get_cached(
    backend: xc.Client,
    computation: ir.Module,
    compile_options: xc.CompileOptions,
    host_callbacks: Sequence[Any],
    executable_devices: xc.DeviceList,
    pgle_profiler: profiler.PGLEProfiler | None = None,
) -> xc.LoadedExecutable:
  sym_name = computation.operation.attributes['sym_name']
  module_name = ir.StringAttr(sym_name).value

  if dumped_to := mlir.dump_module_to_file(computation, "compile"):
    logger.info("Dumped the module to %s.", dumped_to)

  is_multi_process = len(executable_devices.process_indices) > 1

  # An early-exit compile (XLA stops after a pass, as a peak-memory probe asks)
  # serializes its options alone, which deserialize as no executable: it reads
  # nothing of the persistent cache (a PGLE profile's entry included), writes
  # nothing to it and takes part in no agreement on it, whether or not this
  # process uses the cache, as each of its peers compiles it the same way. A
  # stock jaxlib states no early exit, and makes none.
  if getattr(compile_options, "is_early_exit", False):
    return backend_compile_and_load(
        backend, computation, executable_devices, compile_options,
        host_callbacks)

  # A multi-process program's processes settle together each choice the
  # persistent cache makes (`_CacheAgreement`): whether to use it, whether to
  # take a PGLE-optimized entry, whether to read the program or compile it.
  agreement = None
  if (config.agree_cache_reads_between_hosts.value
      and is_multi_process
      and distributed.global_state.client is not None):
    try:
      agreement = _CacheAgreement(
          distributed.global_state.client, backend, executable_devices,
          computation, compile_options, module_name, host_callbacks)
    except _jax.JaxRuntimeError as ex:
      # The request has no identity to agree under, as it has no cache key:
      # this process, as each of its peers would, compiles it uncached.
      logger.error("compile_or_get_cached: unable to name the cache agreement "
                   "for '%s', compiling it uncached: %s", module_name, ex)
      return backend_compile_and_load(
          backend, computation, executable_devices, compile_options,
          host_callbacks)

  # cache_key: may be None if compilation caching is disabled
  cache_key, compile_options = _resolve_compilation_strategy(
    computation,
    executable_devices,
    compile_options,
    backend,
    pgle_profiler,
    is_multi_process,
    module_name,
    agreement,
  )

  if agreement is not None:
    agreement.settled(cache_key)

  if cache_key is None:
    return backend_compile_and_load(
        backend, computation, executable_devices, compile_options,
        host_callbacks)

  monitoring.record_event('/jax/compilation_cache/compile_requests_use_cache')

  # A compile-only client reads an entry back as an unloaded executable. Under
  # an agreement, each process takes the executable it loaded before it stated
  # its cache, where every process loaded it, and none where they compile.
  if agreement is None:
    cache_retrieval_start = time.monotonic()
    retrieved_executable, retrieved_compile_time = _cache_read(
        module_name, cache_key, compile_options, backend, executable_devices,
        host_callbacks)
    cache_retrieval_time = time.monotonic() - cache_retrieval_start
  else:
    retrieved_executable, retrieved_compile_time, cache_retrieval_time = (
        agreement.taken(cache_key))

  if retrieved_executable is not None:
    assert retrieved_compile_time is not None
    log_persistent_cache_hit(module_name, cache_key)

    monitoring.record_event('/jax/compilation_cache/cache_hits')
    monitoring.record_event_duration_secs(
        '/jax/compilation_cache/compile_time_saved_sec',
        retrieved_compile_time - cache_retrieval_time)

    monitoring.record_event_duration_secs(
        "/jax/compilation_cache/cache_retrieval_time_sec", cache_retrieval_time)

    return retrieved_executable
  util.test_event("compile_after_persistent_compilation_miss")
  # Under an agreement every process compiles: a compile only the first
  # process entered would leave its peers waiting for its binary while it
  # waits inside a compile they never enter.
  if (
      config.share_binary_between_hosts.value
      and agreement is None
      and is_multi_process
      and distributed.global_state.client is not None
  ):
    log_persistent_cache_miss(module_name, cache_key)
    return _compile_and_share_module(
        backend,
        computation,
        executable_devices,
        compile_options,
        host_callbacks,
        distributed.global_state.client,
        module_name,
        cache_key,
        min(executable_devices, key=lambda device: device.id).process_index,
    )
  else:
    log_persistent_cache_miss(module_name, cache_key)
    return _compile_and_write_cache(
        backend,
        computation,
        executable_devices,
        compile_options,
        host_callbacks,
        module_name,
        cache_key,
    )


# When PGLE is enabled there might be 3 types of situations:
# 1. PGLE optimized module (the one which was recompiled with FDO profile) is
# in the persistent cache. In this case the module should be returned from
# cache and PGLE should be disabled for this module. Is module is stored in
# the persistent cache under the "pgle_optimized_cache_key", which is
# calculated by replacing the FDO profile with a sentinel value that identifies
# that the module was optimized with PGLE.
# 2. PGLE profiled module is not in the persistent cache and the module is
# getting built with an FDO profile. In this case we need to share the FDO
# profile with any other processes and store the result under the
# "pgle_optimized_cache_key" so later in case 1 we will be able to find the
# module.
# 3. PGLE profiled module is not in the persistent cache and the module is
# getting compiled to be PGLEd (FDO profile is empty). In this case we need to
# simply return the non-PGLE profiled module from the persistent cache if it
# exists, and otherwise compile it.
#
# If the compilation_cache_expect_pgle option is set then in case 1 the PGLE
# optimized module will be loaded even if PGLE is not enabled in the current
# process. This is useful if we want to combine the use of PGLE with other
# profiling tools (e.g. Nsight Systems) that cannot co-exist with PGLE due to
# contention for CUPTI resources.
def _resolve_compilation_strategy(
    computation: ir.Module,
    devices: xc.DeviceList,
    compile_options: xc.CompileOptions,
    backend: xc.Client,
    pgle_profiler: profiler.PGLEProfiler | None,
    is_multi_process: bool,
    module_name: str,
    agreement: _CacheAgreement | None = None,
) -> tuple[str | None, xc.CompileOptions]:
  is_auto_pgle_used = (
      config.enable_pgle.value and config.pgle_profiling_runs.value > 0
  )

  get_cache_key = partial(_get_cache_key, backend=backend,
                          computation=computation, devices=devices)

  if is_auto_pgle_used or config.compilation_cache_expect_pgle.value:
    # This can be None if cache key generation fails.
    pgle_optimized_cache_key = get_cache_key(compile_options,
                                             override_fdo_profile=b"pgle profiled")
    # TODO(b/376647494): remove the workaround when the bug is fixed; the JAX
    # profiler cannot collect sufficiently detailed profile data for PGLE if
    # command buffers / CUDA graphs are enabled. Therefore disable command
    # buffers when compiling for PGLE data collection, but not if AutoPGLE is
    # not enabled, and not when re-compiling using PGLE data. This condition
    # includes `compilation_cache_expect_pgle` so that slow-to-compile modules
    # that are not executed often enough to trigger re-compilation will still
    # be cached between an "enable_pgle" run and an "expect_pgle" run.
    first_pass_compile_options = copy.deepcopy(compile_options)
    # The first pass compiles with no profile: a profile one process holds and
    # its peers lack keys and compiles none of theirs (`_CacheAgreement`).
    first_pass_compile_options.executable_build_options.fdo_profile = b""
    first_pass_compile_options.env_option_overrides += [
      ("xla_gpu_enable_command_buffer", ""),
    ]
  else:
    pgle_optimized_cache_key = None
    first_pass_compile_options = compile_options

  # This can be None if cache key generation fails or caching is disabled
  cache_key = get_cache_key(first_pass_compile_options)

  if agreement is not None:
    # Every process states what its cache gave it, and uses its cache only
    # where every process can: one that could not derive a key, or uses no
    # cache, states so and compiles beside its peers.
    profile = compile_options.executable_build_options.fdo_profile
    agreement.state(cache_key, first_pass_compile_options,
                    pgle_optimized_cache_key, compile_options,
                    profiled=bool(is_auto_pgle_used and profile))
    if not agreement.cached:
      cache_key = pgle_optimized_cache_key = None

  if cache_key is not None and pgle_optimized_cache_key is not None:
    # The compilation cache is enabled and AutoPGLE is enabled/expected
    if (agreement.held(pgle_optimized_cache_key) if agreement is not None
        else _is_executable_in_cache(backend, pgle_optimized_cache_key)):
      if config.compilation_cache_expect_pgle.value:
        logger.info(f"PGLE-optimized {module_name} loaded from compilation cache")
      # No need to record N profiles in this case
      if pgle_profiler is not None:
        pgle_profiler.disable()
      return pgle_optimized_cache_key, compile_options
    elif (config.compilation_cache_expect_pgle.value
          and _is_executable_in_cache(backend, cache_key)):
      # No PGLE-optimized module found in the persistent cache, and the user
      # asserted (expect_pgle) that this miss was unexpected
      warnings.warn(f"PERSISTENT CACHE MISS for PGLE-optimized {module_name} "
                    "despite non-PGLE hit; it may not have been executed "
                    "enough times when the cache was populated")

  # Under an agreement, every process recompiles with PGLE's profiles or none
  # does: one whose profile came back empty while a peer's did not would take
  # another collective than its peers (sharing the profiles, or the compile).
  if (agreement.profiled if agreement is not None else (
      is_auto_pgle_used
      and compile_options.executable_build_options.fdo_profile is not None
      and len(compile_options.executable_build_options.fdo_profile))):
    # Profile data are available to trigger a PGLE-optimized recompilation;
    # store under `pgle_optimized_cache_key` if the cache is enabled
    if is_multi_process and distributed.global_state.client is not None:
      compile_options.executable_build_options.fdo_profile = (
        _share_fdo_profiles(
            computation,
            devices,
            compile_options,
            backend,
            distributed.global_state.client,
            min(devices, key=lambda device: device.id).process_index,
        )
      )
    return pgle_optimized_cache_key, compile_options
  else:
    # Compile for PGLE collection, store under `cache_key` if the cache is
    # enabled. This is also the AutoPGLE-disabled path.
    return cache_key, first_pass_compile_options

def _get_cache_key(
    options: xc.CompileOptions,
    backend: xc.Client,
    computation: ir.Module,
    devices: xc.DeviceList,
    override_fdo_profile: bytes | None = None) -> str | None:
  if not compilation_cache.is_cache_used(backend):
    return None
  if override_fdo_profile is not None:
    options = copy.deepcopy(options)
    options.executable_build_options.fdo_profile = override_fdo_profile
  try:
    return compilation_cache.get_cache_key(
        computation,
        devices,
        options,
        backend,
        config.remove_custom_partitioning_ptr_from_cache_key.value,
    )
  except _jax.JaxRuntimeError as ex:
    logger.error("compile_or_get_cached: unable to generate cache key, "
                  "skipping the cache: %s", ex)
  return None

# The process that has the lowest device ID should share FDO profile before
# compilation with other processes.
def _share_fdo_profiles(
    computation: ir.Module,
    devices: xc.DeviceList,
    compile_options: xc.CompileOptions,
    backend: xc.Client,
    global_client: lib._jax.DistributedRuntimeClient,
    min_process_id
) -> bytes:
  sym_name = computation.operation.attributes['sym_name']
  module_name = ir.StringAttr(sym_name).value
  fdo_profile = compile_options.executable_build_options.fdo_profile
  if len(fdo_profile) == 0:
    return fdo_profile

  compile_options.executable_build_options.fdo_profile = b""
  try:
    profile_key = (
        compilation_cache.get_cache_key(
            computation,
            devices,
            compile_options,
            backend,
            ignore_custom_partitioning=True,
        )
        + "_fdo_sync"
    )
  except _jax.JaxRuntimeError as ex:
    logger.error(
        "compile_or_get_cached: unable to generate cache key, "
        "skipping the fdo profile sharing: %s",
        ex,
    )
    return fdo_profile

  if profile_key in _share_fdo_profiles.modules_profiles:  # pyrefly: ignore[missing-attribute]
    return _share_fdo_profiles.modules_profiles[profile_key]  # pyrefly: ignore[missing-attribute]

  share_timeout = config.share_binary_between_hosts_timeout_ms.value
  if distributed.global_state.process_id == min_process_id:
    logger.debug(
        "Module %s. Sharing FDO profile. Process %d.",
        module_name,
        min_process_id,
    )
    global_client.key_value_set_bytes(profile_key, fdo_profile)
  else:
    logger.debug(
        "Module %s. Waiting for FDO profile which should be set by process %d.",
        module_name,
        min_process_id,
    )
    fdo_profile = global_client.blocking_key_value_get_bytes(
        profile_key, share_timeout
    )

  _share_fdo_profiles.modules_profiles[profile_key] = fdo_profile  # pyrefly: ignore[missing-attribute]
  return fdo_profile


_share_fdo_profiles.modules_profiles = {}  # pyrefly: ignore[missing-attribute]


# The process with the first_process_id should compile the module and write it
# to the K-V storage.
def _compile_and_share_module(
    backend: xc.Client,
    computation: ir.Module,
    executable_devices: xc.DeviceList,
    compile_options: xc.CompileOptions,
    host_callbacks: Sequence[Any],
    global_client: lib._jax.DistributedRuntimeClient,
    module_name: str,
    cache_key: str,
    first_process_id: int
) -> xc.LoadedExecutable:
  share_timeout = config.share_binary_between_hosts_timeout_ms.value
  # What the hosts share is keyed by its memory limit too: a compile stopped at
  # a smaller limit serves no request at a larger one, as the disk cache, which
  # writes no stopped compile, can key without it.
  shared = _shared_key(cache_key, compile_options)

  if shared in _compile_and_share_module.modules_cache:  # pyrefly: ignore[missing-attribute]
    return _compile_and_share_module.modules_cache[shared]  # pyrefly: ignore[missing-attribute]

  if distributed.global_state.process_id == first_process_id:
    logger.debug("Process %d compiling and sharing module: %s",
                 first_process_id, module_name)
    executable = _compile_and_write_cache(
        backend,
        computation,
        executable_devices,
        compile_options,
        host_callbacks,
        module_name,
        cache_key,
    )
    serialized_executable = backend.serialize_executable(executable)
    serialized_executable = compilation_cache.compress_executable(
        serialized_executable
    )
    global_client.key_value_set_bytes(shared, serialized_executable)
  else:
    logger.debug("Waiting for module: %s from process %d", module_name,
                 first_process_id)
    serialized_executable = global_client.blocking_key_value_get_bytes(
        shared, share_timeout
    )
    serialized_executable = compilation_cache.decompress_executable(
        serialized_executable
    )
    executable = backend.deserialize_executable(
        serialized_executable, executable_devices, compile_options,
        host_callbacks)

  _compile_and_share_module.modules_cache[shared] = executable  # pyrefly: ignore[missing-attribute]
  return executable


def _shared_key(cache_key: str, compile_options: xc.CompileOptions) -> str:
  """`cache_key` and the GPU memory limit the compile takes (`_memory_limit`):
  what hosts sharing a compile, and a process keeping one, key it by, so a
  compile stopped at a smaller limit serves no request at a larger one, every
  other option as the disk key reads it, alike across hosts."""
  return f"{cache_key}-limit{_memory_limit(compile_options)}"


def _memory_limit(compile_options: xc.CompileOptions) -> int:
  """The xla_gpu_memory_limit_early_exit_bytes a compile takes, as XLA reads it:
  its last override, else its debug option, which XLA_FLAGS set as the options
  were made and an explicit 0 (no limit) replaces; 0 on a jaxlib without it."""
  overridden = [
      value for name, value in compile_options.env_option_overrides
      if name.lstrip("-") == "xla_gpu_memory_limit_early_exit_bytes"]
  if overridden:
    return int(overridden[-1])
  debug_options = compile_options.executable_build_options.debug_options
  return int(getattr(debug_options, "xla_gpu_memory_limit_early_exit_bytes", 0))


_compile_and_share_module.modules_cache = {}  # pyrefly: ignore[missing-attribute]


def _compile_and_write_cache(
    backend: xc.Client,
    computation: ir.Module,
    executable_devices: xc.DeviceList,
    compile_options: xc.CompileOptions,
    host_callbacks: Sequence[Any],
    module_name: str,
    cache_key: str,
) -> xc.LoadedExecutable:
  start_time = time.monotonic()
  executable = backend_compile_and_load(
      backend, computation, executable_devices, compile_options, host_callbacks
  )
  compile_time = time.monotonic() - start_time
  if _stopped_by_memory_limit(executable, backend):
    logger.log(
        logging.WARNING if config.explain_cache_misses.value else logging.DEBUG,
        "Not writing persistent cache entry for '%s': its compile stopped at "
        "its memory limit", module_name)
  else:
    _cache_write(cache_key, compile_time, module_name, backend, executable)
  return executable


def _stopped_by_memory_limit(executable: Any, backend: xc.Client) -> bool:
  """Whether `executable`'s compile stopped at its GPU memory limit
  (xla_gpu_memory_limit_early_exit_bytes), as XLA states it in its memory stats
  (`stopped_at_memory_limit`, however the limit was given: an option, an
  override, XLA_FLAGS). Its cache key leaves the limit out, so such an
  executable, which refuses to run, is never written: a run under a larger
  limit would read it. On a GPU, stats that cannot say (they raise, or state no
  verdict) read as stopped: written never, rather than wrongly. No other
  backend takes the limit."""
  if backend.platform not in ("cuda", "rocm", "gpu"):
    return False
  try:
    stats = executable.get_compiled_memory_stats()
  except (xc.XlaRuntimeError, NotImplementedError):
    return True
  stopped = getattr(stats, "stopped_at_memory_limit", None)
  return True if stopped is None else bool(stopped)


def _should_raise_persistent_cache_error(ex: Exception) -> bool:
  """Returns True if the exception should be raised, False if it should be warned."""
  return (
      config.raise_persistent_cache_errors.value or
      isinstance(ex, compilation_cache.CacheVerificationError)
  )


class _CacheAgreement:
  """What the processes of one multi-process program settle together of their
  persistent caches (`jax_agree_cache_reads_between_hosts`), in one round over
  the distributed client: each states whether it uses its cache with a key, and
  which of the program's entries its cache gave it, loaded (`state`): the
  PGLE-optimized one, else the first pass's, as JAX reads them. The processes
  use their caches only where every one does (`cached`), and take an entry only
  where every one loaded it (`held`), each the executable it loaded
  (`taken`): otherwise every process compiles, so none skips a compile its
  peers enter together (GPU autotuning sharded across hosts waits for every
  process), as one whose entry is present but unreadable, or evicted between
  a probe and a read, otherwise would. Each states too whether it holds a PGLE
  profile to recompile with, and the processes recompile with the profiles
  only where every one holds one (`profiled`), so all share them, or none
  does, where one's trace came back empty. JAX writes every entry from process 0
  alone (`_cache_write`): processes that read one cache hold what process 0
  wrote, and where each keeps a cache of its own, only process 0's holds a
  program, so every process compiles it again.

  The round is named by the program's processes and the request itself: its
  key as the persistent cache derives it, invariant across processes (the
  module canonicalized, device assignment stripped), with its FDO profile
  overridden, which each process holds locally until PGLE shares it, and the
  memory limit that key leaves out (`_memory_limit`). A process that uses no
  cache names it so too, and requests at two limits never pair; requests alike,
  made again, take rounds in turn. It is two barriers of the coordination
  service among those processes, each bounded by
  `jax_agree_cache_reads_between_hosts_timeout_ms`, whose expiry fails the
  compile with the service's account of the processes that never stated (one
  naming another request among them); the first process deletes the round once
  every process has read it. Once the key is chosen (`settled`), each process
  logs the keys stated, the processes holding it and the choice, a warning
  where the processes' caches or keys differ, and records a read it declined
  (/jax/compilation_cache/cache_reads_declined)."""

  _occurrences: dict[str, int] = {}
  _occurring = threading.Lock()

  def __init__(self, global_client: lib._jax.DistributedRuntimeClient,
               backend: xc.Client, executable_devices: xc.DeviceList,
               computation: ir.Module, compile_options: xc.CompileOptions,
               module_name: str, host_callbacks: Sequence[Any]):
    self._client = global_client
    self._backend = backend
    self._devices = executable_devices
    self._processes = sorted(executable_devices.process_indices)
    self._module_name = module_name
    self._host_callbacks = host_callbacks
    unprofiled = copy.deepcopy(compile_options)
    unprofiled.executable_build_options.fdo_profile = b"agreed"
    request = cache_key_lib.get(
        computation, executable_devices, unprofiled, backend,
        ignore_custom_partitioning=(
            config.remove_custom_partitioning_ptr_from_cache_key.value))
    participants = ",".join(map(str, self._processes))
    self._request = (
        hashlib.sha256(participants.encode()).hexdigest()[:16] + "/"
        + hashlib.sha256(
            f"{request}/limit{_memory_limit(compile_options)}".encode()
        ).hexdigest())
    self._loaded: dict[str, tuple[xc.LoadedExecutable, int, float]] = {}
    self._stated: dict[int, dict] = {}
    self.cached = False
    self.profiled = False

  def _load(self, key: str, compile_options: xc.CompileOptions) -> bool:
    """Whether this process's cache gave it the program under `key`, loaded
    with `compile_options` and kept for `taken`."""
    began = time.monotonic()
    executable, compile_time = _cache_read(
        self._module_name, key, compile_options, self._backend, self._devices,
        self._host_callbacks)
    if executable is None:
      return False
    assert compile_time is not None
    self._loaded[key] = (executable, compile_time, time.monotonic() - began)
    return True

  def state(self, cache_key: str | None,
            first_pass_options: xc.CompileOptions, pgle_key: str | None,
            pgle_options: xc.CompileOptions, *, profiled: bool) -> None:
    """State this process's cache, its PGLE-optimized entry loaded where it
    holds one and its first pass's entry where not, and whether it holds a
    PGLE profile to recompile with (`profiled`), and read every process's, in
    one round."""
    if cache_key is not None and not (
        pgle_key is not None and self._load(pgle_key, pgle_options)):
      self._load(cache_key, first_pass_options)
    word = json.dumps({"key": cache_key, "held": sorted(self._loaded),
                       "profiled": profiled})
    with self._occurring:
      occurrence = self._occurrences[self._request] = (
          self._occurrences.get(self._request, -1) + 1)
    directory = f"jax_cache_read/{self._request}/{occurrence}"
    process_id = distributed.global_state.process_id
    timeout_ms = config.agree_cache_reads_between_hosts_timeout_ms.value
    self._client.key_value_set(f"{directory}/{process_id}", word)
    try:
      self._client.wait_at_barrier(f"{directory}/stated", timeout_ms,
                                   self._processes)
      self._stated = {
          int(entry.rsplit("/", 1)[-1]): json.loads(value)
          for entry, value in self._client.key_value_dir_get(directory)}
      self._client.wait_at_barrier(f"{directory}/read", timeout_ms,
                                   self._processes)
    except _jax.JaxRuntimeError as error:
      raise RuntimeError(
          f"the processes {self._processes} compiling '{self._module_name}' did "
          f"not all state within {timeout_ms / 1000:.0f} s whether their "
          f"persistent compilation caches hold it (its request "
          f"{self._request}, occurrence {occurrence}): {error}") from error
    if process_id == self._processes[0]:
      self._client.key_value_delete(directory)
    self.cached = None not in {said["key"] for said in self._stated.values()}
    self.profiled = all(said["profiled"] for said in self._stated.values())

  def _holders(self, key: str | None) -> list[int]:
    """The processes that loaded the program under `key`."""
    return [process for process, said in sorted(self._stated.items())
            if key is not None and key in said["held"]]

  def held(self, key: str) -> bool:
    """Whether every process loaded the program under `key`."""
    return self.cached and len(self._holders(key)) == len(self._processes)

  def settled(self, key: str | None) -> None:
    """Log the choice made for `key`, the entry the processes read or compile
    (None, uncached), record a read this process declined and drop what it
    loaded where the processes compile."""
    reads = key is not None and self.held(key)
    holders = self._holders(key)
    stated_keys = {said["key"] for said in self._stated.values()}
    differ = len(stated_keys) > 1 or 0 < len(holders) < len(self._processes)
    if self._loaded and not reads:
      monitoring.record_event('/jax/compilation_cache/cache_reads_declined')
    if not reads:
      # A declined executable holds no device memory through the compile.
      self._loaded.clear()
    logger.log(
        logging.WARNING if differ else logging.DEBUG,
        "Persistent compilation cache for '%s': the processes state keys %s "
        "and processes %s of %s loaded %r, so every process %s it",
        self._module_name, sorted(map(str, stated_keys)), holders,
        self._processes, key, "reads" if reads else "compiles")

  def taken(self, key: str) -> tuple[xc.LoadedExecutable | None, int | None,
                                     float]:
    """The executable this process loaded under `key`, its compile time and
    its load's seconds, where every process loaded it; else none. What it
    loaded under any other key is dropped."""
    loaded = self._loaded.pop(key, None) if self.held(key) else None
    self._loaded.clear()
    return (None, None, 0.0) if loaded is None else loaded


def _is_executable_in_cache(backend, cache_key) -> bool:
  """Checks if executable is presented in cache on a given key
  """
  try:
    return compilation_cache.is_executable_in_cache(backend, cache_key)
  except Exception as ex:
    if _should_raise_persistent_cache_error(ex):
      raise
    warnings.warn(
        f"Error reading persistent compilation cache entry for "
        f"'{cache_key}': {type(ex).__name__}: {ex}")
    return False


def _cache_read(
    module_name: str, cache_key: str, compile_options: xc.CompileOptions,
    backend: xc.Client, executable_devices: xc.DeviceList,
    host_callbacks: Sequence[Any],
) -> tuple[xc.LoadedExecutable | None, int | None]:
  """Looks up the `computation` and it's compilation time in the persistent
  compilation cache repository.
  """
  try:
    return compilation_cache.get_executable_and_time(
        cache_key, compile_options, backend, executable_devices,
        host_callbacks)
  except Exception as ex:
    # A compile-only client whose plugin deserializes no unloaded executable
    # (it has no PJRT_ExecutableDeserialize_Extension) reads nothing back.
    if (isinstance(backend, _jax.CompileOnlyPyClient)
        and isinstance(ex, _jax.JaxRuntimeError)
        and ex.error_code_string == "UNIMPLEMENTED"):
      return None, None
    if _should_raise_persistent_cache_error(ex):
      raise
    warnings.warn(
        f"Error reading persistent compilation cache entry for "
        f"'{module_name}': {type(ex).__name__}: {ex}")
    return None, None


def _cache_write(cache_key: str,
                 compile_time_secs: float,
                 module_name: str,
                 backend: xc.Client,
                 executable: xc.LoadedExecutable) -> None:
  """Writes the `serialized_computation` and its compilation time to the
  persistent compilation cache repository.
  """
  # Only write cache entries from the first process. Otherwise we create
  # problems with contention for writes on some filesystems, e.g., GCS.
  log_priority = (logging.WARNING
                  if config.explain_cache_misses.value
                  and compilation_cache.is_persistent_cache_enabled()
                  else logging.DEBUG)
  if distributed.global_state.process_id != 0:
    logger.log(log_priority,
               "Not writing persistent cache entry since process_id != 0")
    return

  min_compile_time = config.persistent_cache_min_compile_time_secs.value
  if compile_time_secs < min_compile_time:
    logger.log(
        log_priority,
        "Not writing persistent cache entry for '%s' because it took < %.2f "
        "seconds to compile (%.2fs)", module_name, min_compile_time,
        compile_time_secs)
    return
  else:
    logger.debug(
        "'%s' took at least %.2f seconds to compile (%.2fs)",
        module_name, min_compile_time, compile_time_secs)

  try:
    compilation_cache.put_executable_and_time(
        cache_key, module_name, executable, backend, int(compile_time_secs))
  except Exception as ex:
    if _should_raise_persistent_cache_error(ex):
      raise
    warnings.warn(
        f"Error writing persistent compilation cache entry for "
        f"'{module_name}': {type(ex).__name__}: {ex}")
