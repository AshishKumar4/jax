# Copyright 2021 The JAX Authors.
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

from collections import Counter
import glob
import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import types
import threading
import unittest
from unittest import mock
from unittest import SkipTest

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import jit
from jax import lax
from jax import numpy as jnp
from jax import pmap
from jax._src import compilation_cache as cc
from jax._src import compiler
from jax._src import config
from jax._src import distributed
from jax._src import monitoring
from jax._src import path as pathlib
from jax._src import test_util as jtu
from jax._src import test_warning_util
from jax._src import xla_bridge
from jax._src.compilation_cache_interface import CacheInterface
from jax._src.lib import xla_client as xc
from jax.interpreters import pxla
from jax.sharding import PartitionSpec as P
import numpy as np


config.parse_flags_with_absl()

FAKE_COMPILE_TIME = 10
_counts = Counter()  # Map event name to count

def increment_event_count(event):
  _counts[event] += 1

monitoring.register_event_listener(increment_event_count)


def msg_exists_in_logs(msg: str, records: list[logging.LogRecord],
                       level: int | None = None) -> bool:
  return any(msg in record.getMessage() for record in records
             if level is None or level == record.levelno)


# Returns a tuple of (cleaned HLO string, list of backend configs).
# Unfortunately, the order of the fields can be different, so we need to match them separately.
def extract_and_normalize_backend_configs(hlo: str) -> tuple[str, list]:
  configs = []

  def replace_config(match):
    config_str = match.group(1)
    try:
      config = json.loads(config_str)
      configs.append(config)
    except json.JSONDecodeError:
      configs.append(config_str)
    return f", backend_config=<placeholder_{len(configs)-1}>"

  clean_hlo = re.sub(
      r", backend_config=(\{.*\}|'[^']*'|\"[^\"]*\")$",
      replace_config,
      hlo,
      flags=re.MULTILINE,
  )
  return clean_hlo, configs


class InMemoryCache(CacheInterface):
    """An in-memory cache for testing purposes."""

    # not used, but required by `CacheInterface`
    _path = pathlib.Path()

    def __init__(self):
        self._cache: dict[str, bytes] = {}

    def get(self, key: str) -> bytes | None:
        return self._cache.get(key)

    def put(self, key: str, value: bytes) -> None:
        self._cache[key] = value

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)


def count_cache_items() -> int:
  return 0 if cc._cache is None else len(cc._cache)


def clear_cache() -> None:
  if cc._cache is not None:
    cc._cache.clear()


@jtu.thread_unsafe_test_class()  # mocking isn't thread-safe
class CompilationCacheTestCase(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    cc.reset_cache()
    cc._cache = InMemoryCache()

  def tearDown(self):
    cc.reset_cache()
    super().tearDown()


@jtu.with_config(
    jax_enable_compilation_cache=True,
    jax_raise_persistent_cache_errors=True,
    jax_persistent_cache_min_compile_time_secs=0,
    jax_persistent_cache_min_entry_size_bytes=0,
)
class CompilationCacheTest(CompilationCacheTestCase):
  def setUp(self):
    # Skip before calling the base setUp, which replaces the compilation cache
    # object. If setUp raises, tearDown does not run, so the cache would never
    # be reset.
    supported_platforms = ["tpu", "gpu", "cpu"]

    if not jtu.test_device_matches(supported_platforms):
      raise SkipTest(
          "serialize executable only works on " + ",".join(supported_platforms)
      )
    super().setUp()

  def test_reset_during_initialization_leaves_no_cache(self):
    # A reset that runs while another thread builds the cache waits for the build and then clears it,
    # so the next compile initializes the cache again rather than keep the one the reset was meant to
    # drop.
    timeout = 60
    path = self.create_tempdir().full_path
    entered, proceed, contending = threading.Event(), threading.Event(), threading.Event()
    real_get_file_cache, real_mutex = cc.get_file_cache, cc._cache_initialized_mutex

    class SignallingMutex:
      """The initialization mutex, signalling just before the reset tries to take it."""

      def __enter__(self):
        if threading.current_thread().name == "reset":
          contending.set()
        return real_mutex.__enter__()

      def __exit__(self, *exc_info):
        return real_mutex.__exit__(*exc_info)

    def slow(cache_path):
      entered.set()
      if not proceed.wait(timeout):
        raise TimeoutError("the initialization was never let proceed")
      return real_get_file_cache(cache_path)

    def initialize():
      # The cache directory is thread-local configuration: the initializing thread sets its own.
      with config.compilation_cache_dir(path):
        cc._initialize_cache()

    cc.reset_cache()
    initializing = threading.Thread(target=initialize)
    resetting = threading.Thread(target=cc.reset_cache, name="reset")
    try:
      with (mock.patch.object(cc, "get_file_cache", side_effect=slow),
            mock.patch.object(cc, "_cache_initialized_mutex", SignallingMutex())):
        initializing.start()
        self.assertTrue(entered.wait(timeout), "the initialization never built a cache")
        resetting.start()
        self.assertTrue(contending.wait(timeout), "the reset never reached the mutex")
        proceed.set()
        initializing.join(timeout)
        resetting.join(timeout)
        self.assertFalse(initializing.is_alive(), "the initialization never ended")
        self.assertFalse(resetting.is_alive(), "the reset never ended")
    finally:
      proceed.set()
      for thread in (initializing, resetting):
        if thread.ident is not None:
          thread.join(timeout)
    self.assertIsNone(cc._cache)
    self.assertFalse(cc._cache_initialized)
    self.assertFalse(cc._cache_checked)
    with config.compilation_cache_dir(path):
      cc._initialize_cache()
    self.assertIsNotNone(cc._cache)
    self.assertTrue(cc._cache_initialized)

  def test_reentrant_listener_and_logger_can_reset_cache_without_deadlock(self):
    # Synchronous monitoring listeners and logging handlers run after
    # `_cache_initialized_mutex` is released, so calling `reset_cache()` inside
    # them cannot self-deadlock on the non-reentrant lock.
    backend = xla_bridge.get_backend()
    path = self.create_tempdir().full_path
    seen_events: list[str] = []
    seen_logs: list[str] = []
    results: list[bool] = []
    errors: list[BaseException] = []

    def listener(event: str) -> None:
      if event in (
          "/jax/compilation_cache/tasks_using_cache",
          "/jax/compilation_cache/task_disabled_cache",
      ):
        seen_events.append(event)
        cc.reset_cache()

    class ReentrantHandler(logging.Handler):
      def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Initialized persistent compilation cache" in msg and not seen_logs:
          seen_logs.append(msg)
          cc.reset_cache()

    handler = ReentrantHandler(level=logging.DEBUG)
    prev_level = cc.logger.level

    def run_checks() -> None:
      try:
        cc.reset_cache()
        with config.enable_compilation_cache(True):
          results.append(cc.is_cache_used(backend))
        with config.enable_compilation_cache(False):
          results.append(cc.is_cache_used(backend))
        with (
            config.enable_compilation_cache(True),
            config.compilation_cache_dir(path),
        ):
          cc._initialize_cache()
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    monitoring.register_event_listener(listener)
    cc.logger.addHandler(handler)
    cc.logger.setLevel(logging.DEBUG)
    try:
      worker = threading.Thread(target=run_checks, daemon=True)
      worker.start()
      worker.join(timeout=10)
      self.assertFalse(
          worker.is_alive(),
          "listener or logger calling reset_cache() deadlocked",
      )
    finally:
      cc.logger.removeHandler(handler)
      cc.logger.setLevel(prev_level)
      monitoring.unregister_event_listener(listener)

    self.assertEqual(errors, [])
    self.assertEqual(results, [True, False])
    self.assertEqual(
        seen_events,
        [
            "/jax/compilation_cache/tasks_using_cache",
            "/jax/compilation_cache/task_disabled_cache",
        ],
    )
    self.assertLen(seen_logs, 1)
    self.assertIsNone(cc._cache)
    self.assertFalse(cc._cache_initialized)
    self.assertFalse(cc._cache_checked)

  def test_get_no_executable(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xc.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    key = cc.get_cache_key(computation, devices, compile_options, backend)
    executable, compile_time = cc.get_executable_and_time(
        key, compile_options, backend, devices)
    self.assertIsNone(executable)
    self.assertIsNone(compile_time)

  def test_create_compile_options_device_list_and_ndarray(self):
    def add(x, y):
      return x + y

    computation = jax.jit(add).lower(1, 1).compiler_ir()
    local_devs = tuple(jax.local_devices())
    da = xc.DeviceList(local_devs)
    np_devs = np.array(local_devs, dtype=object)
    backend = xla_bridge.get_backend()
    opts_from_dl = pxla.create_compile_options(
        computation, False, [False, False], [False], backend, da, {}
    )
    opts_from_np = pxla.create_compile_options(
        computation, False, [False, False], [False], backend, np_devs, {}
    )
    self.assertEqual(
        opts_from_dl.SerializeAsString(), opts_from_np.SerializeAsString()
    )

  def test_diff_executables(self):
    computation1 = str(jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir())
    computation2 = str(jax.jit(lambda x, y: x * y).lower(2, 2).compiler_ir())
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    executable_devices = xc.DeviceList(tuple(backend.local_devices()))
    executable1 = backend.compile_and_load(
        computation1, executable_devices, compile_options)
    executable2 = backend.compile_and_load(
        computation2, executable_devices, compile_options)
    cc.put_executable_and_time(
        "key1", "computation1", executable1, backend, FAKE_COMPILE_TIME)
    cc.put_executable_and_time(
        "key2", "computation2", executable2, backend, FAKE_COMPILE_TIME)
    self.assertNotEqual(
        cc.get_executable_and_time(
            "key1", compile_options, backend, executable_devices)[0],
        cc.get_executable_and_time(
            "key2", compile_options, backend, executable_devices)[0]
    )

  def test_put_executable(self):
    computation = (
        jax.jit(lambda x, y: x + y)
        .lower(np.int32(1), np.int32(1))
        .compiler_ir()
    )
    devices = xc.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    executable = backend.compile_and_load(
        str(computation), devices, compile_options)
    key = cc.get_cache_key(computation, devices, compile_options, backend)
    cc.put_executable_and_time(
        key, "alambda", executable, backend, FAKE_COMPILE_TIME)
    executable_retrieved, compile_time_retrieved = cc.get_executable_and_time(
        key, compile_options, backend, devices)
    inputs_to_executable = (
        jnp.array(1, dtype=np.int32),
        jnp.array(2, dtype=np.int32),
    )
    expected = executable.execute(inputs_to_executable)
    actual = executable_retrieved.execute(inputs_to_executable)
    self.assertEqual(expected, actual)
    self.assertEqual(FAKE_COMPILE_TIME, compile_time_retrieved)

  def test_pmap(self):
    f = pmap(lambda x: x - lax.psum(x, "i"), axis_name="i")
    x = np.arange(jax.device_count(), dtype=np.int32)
    f(x)
    self.assertEqual(count_cache_items(), 1)
    x = np.arange(jax.device_count(), dtype=np.float32)
    f(x)
    self.assertEqual(count_cache_items(), 2)
    # TODO: create a test for calling pmap with the same input more than once

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist}',
           hoist=hoist)
      for hoist in (True, False)
  )
  def test_pmap_with_consts(self, hoist):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist else -1))
    const = jnp.array([42, 43], dtype=np.int32)
    clear_cache()
    f = pmap(lambda x: x - lax.psum(x, "i") + const[0], axis_name="i")
    x = np.arange(jax.device_count(), dtype=np.int32)
    self.assertAllClose(f(x), x - np.sum(x, dtype=np.int32) + np.int32(42))
    self.assertEqual(count_cache_items(), 1)

    const1 = jnp.array([142, 143], dtype=np.int32)  # another const
    f1 = pmap(lambda x: x - lax.psum(x, "i") + const1[0], axis_name="i")
    expected_compilations = 0 if hoist else 1
    self.assertCacheMisses(lambda: f1(x),
                           lowering=1,
                           compilation_after_persistent_cache_miss=expected_compilations)
    self.assertAllClose(f1(x), x - np.sum(x, dtype=np.int32) + np.int32(142))
    self.assertEqual(count_cache_items(), 1 + expected_compilations)

  def test_jit(self):
    f = jit(lambda x: x * x)
    self.assertCacheMisses(lambda: f(1), lowering=1,
                           compilation_after_persistent_cache_miss=1)
    self.assertEqual(count_cache_items(), 1)
    f1 = jit(lambda x: x * x)
    self.assertCacheMisses(lambda: f1(2), lowering=1,
                           compilation_after_persistent_cache_miss=0)
    f(1.0)
    self.assertEqual(count_cache_items(), 2)

  def test_jit_sharded(self):
    mesh = jtu.create_mesh((2,), 'x')
    with jax.set_mesh(mesh):
      @jax.jit(in_shardings=(P("x"), P("x")), out_shardings=None)
      def f(x, y):
        return x + y

      shape = (8, 8)
      x = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
      f(x, x + 1)
      self.assertEqual(count_cache_items(), 1)
      x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
      f(x, x + 1)
      self.assertEqual(count_cache_items(), 2)

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist}',
           hoist=hoist)
      for hoist in (True, False)
  )
  def test_jit_with_constants(self, hoist):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist else -1))
    const = jnp.array([42, 43])  #  A distinctive shape
    clear_cache()
    f = jit(lambda x: x * const[0])
    self.assertAllClose(f(2), 2 * 42)
    self.assertEqual(count_cache_items(), 1)

    const1 = jnp.array([142, 143])  # The closed over const can be different
    f1 = jit(lambda x: x * const1[0])
    expected_compilations = 0 if hoist else 1
    self.assertCacheMisses(
        lambda: f1(3), lowering=1,
        compilation_after_persistent_cache_miss=expected_compilations)
    self.assertAllClose(f1(3), 3 * 142)
    self.assertEqual(count_cache_items(), 1 + expected_compilations)

  def test_jit_with_host_callback(self):
    calls = []

    def record(x):
      calls.append(int(x))
      return x

    f = jit(lambda x: jax.experimental.io_callback(record, x, x))
    self.assertCacheMisses(
    # block_until_ready to make sure callback fires before we check `calls` below
      lambda: jax.block_until_ready(f(7)),
      lowering=1, compilation_after_persistent_cache_miss=1)
    self.assertEqual(count_cache_items(), 1)
    self.assertEqual(calls, [7])

    # Cache hit with same callback
    f1 = jit(lambda x: jax.experimental.io_callback(record, x, x))
    self.assertCacheMisses(
      lambda: jax.block_until_ready(f1(3)),
      lowering=1, compilation_after_persistent_cache_miss=0)
    self.assertEqual(count_cache_items(), 1)
    self.assertEqual(calls, [7, 3])

    # Cache hit with different callback, same signature
    def record2(x):
      calls.append(int(x) + 1)
      return x

    f2 = jit(lambda x: jax.experimental.io_callback(record2, x, x))
    self.assertCacheMisses(
      lambda: jax.block_until_ready(f2(4)),
      lowering=1, compilation_after_persistent_cache_miss=0)
    self.assertEqual(count_cache_items(), 1)
    self.assertEqual(calls, [7, 3, 5])

    # Cache miss with new signature
    def record3(x):
      calls.append(int(x))
      return x, x

    f3 = jit(lambda x: jax.experimental.io_callback(record3, (x, x), x))
    self.assertCacheMisses(
      lambda: jax.block_until_ready(f3(8)),
      lowering=1, compilation_after_persistent_cache_miss=1)
    self.assertEqual(count_cache_items(), 2)
    self.assertEqual(calls, [7, 3, 5, 8])

  def test_set_cache_dir_after_backends_init(self):
    # This a regression test for #25768
    with config.compilation_cache_dir(None):
      cc.reset_cache()
      backend = xla_bridge.get_backend()

      a = jnp.zeros((2,3))
      self.assertFalse(cc.is_persistent_cache_enabled())
      cache = cc._get_cache(backend)
      self.assertIsNone(cache)  # Not able to create cache

      with tempfile.TemporaryDirectory() as tmp_cache_dir:
        with config.compilation_cache_dir(tmp_cache_dir):
          f = jit(lambda x: x + 1)
          f(a)  # Compile and cache
          self.assertTrue(cc.is_persistent_cache_enabled())
          cache = cc._get_cache(backend)
          self.assertIsNotNone(cache)  # Cache is created

  def test_enable_compilation_cache(self):
    with tempfile.TemporaryDirectory() as tmp_cache_dir:
      with (
        config.enable_compilation_cache(False),
        config.compilation_cache_dir(tmp_cache_dir)
      ):
        cc.reset_cache() # reset cache before testing
        backend = xla_bridge.get_backend()
        f = jit(lambda x: x + 1)
        f(1)  # Compile and cache
        cache = cc._get_cache(backend)
        self.assertIsNone(cache) # Cache should not exist

        with config.enable_compilation_cache(True):
          cc.reset_cache()
          backend = xla_bridge.get_backend()
          g = jit(lambda x: x * 3)
          g(2)
          cache = cc._get_cache(backend)
          self.assertIsNotNone(cache) # Cache should be initialized

  def test_xla_autofdo_profile_version(self):
    original_profile_version = config.jax_xla_profile_version.value
    with config.jax_xla_profile_version(original_profile_version + 1):
      f = jit(lambda x: x * x)
      f(1)
      self.assertEqual(count_cache_items(), 1)
      # Clear the cache directory, then update the profile version and execute
      # again. The in-memory caches should be invalidated and a new persistent
      # cache entry created.
      clear_cache()
      with config.jax_xla_profile_version(original_profile_version + 2):
        f(1)
        self.assertEqual(count_cache_items(), 1)

  def test_cache_write_warning(self):
    f = jit(lambda x: x * x)

    backend = xla_bridge.get_backend()
    with (
      config.raise_persistent_cache_errors(False),
      mock.patch.object(cc._get_cache(backend).__class__, "put") as mock_put,
      test_warning_util.record_warnings() as w,
    ):
      mock_put.side_effect = RuntimeError("test error")
      self.assertEqual(f(2).item(), 4)
    if len(w) != 1:
      print("Warnings:", [str(w_) for w_ in w], flush=True)
    self.assertLen(w, 1)
    self.assertIn(
        (
            "Error writing persistent compilation cache entry "
            "for 'jit__lambda': RuntimeError: test error"
        ),
        str(w[0].message),
    )

  def test_cache_read_warning(self):
    f = jit(lambda x: x * x)

    backend = xla_bridge.get_backend()
    with (
      config.raise_persistent_cache_errors(False),
      mock.patch.object(cc._get_cache(backend).__class__, "get") as mock_get,
      test_warning_util.record_warnings() as w,
    ):
      mock_get.side_effect = RuntimeError("test error")
      # Calling assertEqual with the jitted f will generate two JIT
      # executables: Equal and the lambda function itself.
      self.assertEqual(f(2).item(), 4)
    if len(w) != 1:
      print("Warnings:", [str(w_) for w_ in w], flush=True)
    self.assertLen(w, 1)
    self.assertIn(
        (
            "Error reading persistent compilation cache entry "
            "for 'jit__lambda': RuntimeError: test error"
        ),
        str(w[0].message),
    )

  def test_min_entry_size(self):
    with (
      config.persistent_cache_min_compile_time_secs(0),
      config.persistent_cache_min_entry_size_bytes(1048576),  # 1MiB
    ):
      jit(lambda x: x + 1)(1)
      self.assertEqual(count_cache_items(), 0)

  def test_a_compile_stopped_at_its_memory_limit_is_not_written(self):
    # Its key leaves the limit out, so a stopped executable, which refuses to
    # run, must not be read by a run under a larger limit: XLA's memory stats
    # say whether it stopped; on a GPU, stats that cannot say read as stopped.
    def executable(stopped, raises=False):
      class Stats:
        pass
      stats = Stats()
      if stopped is not None:
        stats.stopped_at_memory_limit = stopped

      class Executable:
        def get_compiled_memory_stats(self):
          if raises:
            raise NotImplementedError("no stats")
          return stats
      return Executable()

    def backend(platform):
      class Backend:
        pass
      found = Backend()
      found.platform = platform
      return found

    self.assertEqual(
        [compiler._stopped_by_memory_limit(executable(stopped, raises),
                                           backend(platform))
         for stopped, raises, platform in (
             (True, False, "cuda"), (False, False, "cuda"),
             (None, False, "cuda"), (None, True, "rocm"),
             (True, False, "cpu"), (None, True, "tpu"))],
        [True, False, True, True, False, False])

  def test_hosts_share_a_compile_by_its_key_and_the_limit_it_takes(self):
    # The disk cache keys a compile without its limit; what hosts share, and a
    # process keeps, is keyed by the limit the compile takes too (its last
    # override, else its debug option, which XLA_FLAGS set as the options were
    # made: an explicit 0, no limit, is never read past to XLA_FLAGS' value),
    # and by nothing else a host may set alone (a dump directory).
    def options(*limits):
      found = compiler.get_compile_options(num_replicas=1, num_partitions=1)
      found.env_option_overrides = [
          ("xla_gpu_memory_limit_early_exit_bytes", limit) for limit in limits]
      return found

    self.assertEqual(
        [compiler._shared_key("key", options(*limits))
         for limits in ((1,), (4 << 30,), (1, 4 << 30))],
        ["key-limit1", f"key-limit{4 << 30}", f"key-limit{4 << 30}"])
    debug = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    debug_options = debug.executable_build_options.debug_options
    if not hasattr(debug_options, "xla_gpu_memory_limit_early_exit_bytes"):
      self.skipTest("this jaxlib has no GPU memory limit option")
    debug_options.xla_gpu_memory_limit_early_exit_bytes = 7
    self.assertEqual(compiler._shared_key("key", debug), "key-limit7")
    unlimited = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    build_options = unlimited.executable_build_options
    build_options.debug_options.xla_gpu_memory_limit_early_exit_bytes = 0
    for flags in ("--xla_dump_to=/host0",
                  "--xla_dump_to=/host1"
                  " --xla_gpu_memory_limit_early_exit_bytes=1"):
      with mock.patch.dict(os.environ, {"XLA_FLAGS": flags}):
        self.assertEqual(compiler._shared_key("key", unlimited), "key-limit0")

  def test_a_jaxlib_without_the_memory_limit_option_keys_by_overrides(self):
    # A stock jaxlib's DebugOptions (macOS, Windows) has no such option: a
    # compile there keys by its overrides alone, and raises nothing.
    stock = types.SimpleNamespace(
        env_option_overrides=[],
        executable_build_options=types.SimpleNamespace(
            debug_options=types.SimpleNamespace()))
    self.assertEqual(compiler._shared_key("key", stock), "key-limit0")
    stock.env_option_overrides = [("xla_gpu_memory_limit_early_exit_bytes", 5)]
    self.assertEqual(compiler._shared_key("key", stock), "key-limit5")

  @jtu.run_on_devices("gpu")
  def test_a_finished_compile_is_read_under_any_limit(self):
    path = self.create_tempdir().full_path

    def entries():
      return len(glob.glob(os.path.join(path, "*-cache")))

    cc.reset_cache()
    try:
      with (
        config.compilation_cache_dir(path),
        config.persistent_cache_min_compile_time_secs(0),
        # Any entry kept, the cache's own minimum left alone (a minimum of 0
        # is replaced at the cache's first use, a global change).
        config.persistent_cache_min_entry_size_bytes(1),
      ):
        f = jit(lambda x: (x @ x.T).sum())
        x = jax.device_put(np.ones((256, 256), np.float32))
        lowered = f.lower(x)
        stopped = lowered.compile(
            {"xla_gpu_memory_limit_early_exit_bytes": 1})
        self.assertTrue(stopped.memory_analysis().stopped_at_memory_limit)
        with self.assertRaises(Exception):
          stopped(x).block_until_ready()
        self.assertEqual(entries(), 0)
        large = lowered.compile(
            {"xla_gpu_memory_limit_early_exit_bytes": 8 << 30})
        self.assertFalse(large.memory_analysis().stopped_at_memory_limit)
        self.assertEqual(entries(), 1)
        # A limit never compiled under, smaller than what the executable holds:
        # the finished compile is read all the same, and runs.
        with jtu.count_compilation_after_persistent_cache_miss() as missed:
          small = lowered.compile({"xla_gpu_memory_limit_early_exit_bytes": 2})
        self.assertEqual((entries(), missed()), (1, 0))
        self.assertEqual(float(small(x)), 256.0 ** 3)
        # The same bytes under any limit: the contents check, compiling again
        # under another, finds none differ.
        cc.reset_cache()
        with config.compilation_cache_check_contents(True):
          lowered.compile({"xla_gpu_memory_limit_early_exit_bytes": 6 << 30})
        self.assertEqual(entries(), 1)
    finally:
      cc.reset_cache()
    # Processes given their limits by XLA_FLAGS read one another's entry: the
    # second, its limit of 2 bytes one no compile fits, reads the first's
    # finished compile and runs it.
    script = (
        "import jax, numpy as np\n"
        "from jax._src import monitoring\n"
        "hits = []\n"
        "monitoring.register_event_listener(\n"
        "    lambda event, **kwargs: hits.append(event))\n"
        "jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)\n"
        "jax.config.update('jax_persistent_cache_min_entry_size_bytes', 1)\n"
        "f = jax.jit(lambda x: (x @ x.T).sum())\n"
        "print(float(f(jax.device_put(np.ones((256, 256), np.float32)))),\n"
        "      hits.count('/jax/compilation_cache/cache_hits'))\n")
    found = []
    for limit in (8 << 30, 2):
      ran = subprocess.run(
          [sys.executable, "-c", script], capture_output=True, text=True,
          check=True, env={
              **os.environ, "JAX_COMPILATION_CACHE_DIR": path,
              "XLA_FLAGS": f"--xla_gpu_memory_limit_early_exit_bytes={limit}"})
      value, hits = ran.stdout.split()[-2:]
      found.append((float(value), int(hits), entries()))
    self.assertEqual(found[1], (256.0 ** 3, 1, found[0][2]))

  def test_min_compile_time(self):
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(0),
    ):
      # Mock time to progress in small intervals so compilation time is small.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 10, 0.1)):
        jit(lambda x: x + 1)(1)
        self.assertEqual(count_cache_items(), 0)

      # Mock time to progress in large intervals so compilation time is large.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
        jit(lambda x: x + 2)(1)
        self.assertEqual(count_cache_items(), 1)

  # This is perhaps related to mocking time.monotonic?
  @unittest.skipIf(platform.system() == "Windows", "Test fails on Windows")
  def test_cache_saving_metric(self):
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(0),
    ):
      durations = Counter()  # Map metric name to time duration.
      def append_metric_duration(metric, duration, **kwargs):
        del kwargs
        durations[metric] += duration

      with jtu.register_event_duration_listener(append_metric_duration):

        # Mock time to create a short compilation time, no cache saved, no cache
        # hit, no metric recorded.
        with mock.patch("time.monotonic", side_effect=np.arange(0, 1, 0.1)):
          jit(lambda x: x + 1)(1)

        jit(lambda x: x + 1)(1)
        self.assertNotIn(
            "/jax/compilation_cache/cache_retrieval_time_sec", durations)
        self.assertNotIn(
            "/jax/compilation_cache/compile_time_saved_sec", durations)

        # Mock time to create a long compilation time, metrics incremented with
        # a cache hit.
        with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
          jit(lambda x: x + 2)(1)

        jit(lambda x: x + 2)(1)
        self.assertGreater(
            durations["/jax/compilation_cache/cache_retrieval_time_sec"], 0)
        self.assertGreater(
            durations["/jax/compilation_cache/compile_time_saved_sec"], 0)

  def test_task_using_cache_metric(self):
    count_before_first_use = _counts[
        "/jax/compilation_cache/tasks_using_cache"]
    jit(lambda x: x + 1)(1)
    count_after_first_use = _counts[
        "/jax/compilation_cache/tasks_using_cache"]
    self.assertEqual(count_after_first_use, count_before_first_use + 1)

    # Verify that the count is incremented only once per task.
    jit(lambda x: x + 3)(3)
    count_after_second_use = _counts[
        "/jax/compilation_cache/tasks_using_cache"]
    self.assertEqual(count_after_second_use, count_after_first_use)

  def test_compile_requests_use_cache_metric(self):
    previous_counts = Counter(_counts)
    jit(lambda x: x + 1)(1)
    jit(lambda x: x + 2)(1)
    jit(lambda x: x + 1)(1)

    self.assertEqual(
        _counts["/jax/compilation_cache/compile_requests_use_cache"]
        - previous_counts["/jax/compilation_cache/compile_requests_use_cache"],
        3)

  @parameterized.parameters(0, 1048576)  # 0 byte, 1 MiB
  def test_cache_misses_metric(self, min_entry_size):
    previous_counts = Counter(_counts)
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(min_entry_size),
    ):
      # Mock time to create a long compilation time and make cache misses.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
        jit(lambda x: x + 1)(1)
        jit(lambda x: x + 2)(1)

    if min_entry_size <= 0:
      self.assertEqual(
          _counts["/jax/compilation_cache/cache_misses"]
          - previous_counts["/jax/compilation_cache/cache_misses"],
          2)
    else:
      self.assertEqual(
          _counts["/jax/compilation_cache/cache_misses"]
          - previous_counts["/jax/compilation_cache/cache_misses"],
          0)

  def test_cache_hits_metric(self):
    previous_counts = Counter(_counts)
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(0),
    ):
      # Mock time to create a long compilation time, cache saved.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
        jit(lambda x: x + 1)(1)
      jit(lambda x: x + 1)(1)

    self.assertEqual(
        _counts["/jax/compilation_cache/cache_hits"]
        - previous_counts["/jax/compilation_cache/cache_hits"],
        1)

  def test_persistent_cache_hit_logging(self):
    jit(lambda x: x + 1)(1)
    msg = "Persistent compilation cache hit"

    # cache hits with `log_compiles` on should be in WARNING when enabled
    with config.log_compiles(True):
      with self.assertLogs(level="WARNING") as log:
        jit(lambda x: x + 1)(1)
      self.assertTrue(msg_exists_in_logs(msg, log.records, logging.WARNING))

  def test_persistent_cache_hit_no_logging(self):
    jit(lambda x: x + 1)(1)
    msg = "Persistent compilation cache hit"

    # cache hits with `log_compiles` off should NOT be in WARNING
    with config.log_compiles(False):
      with self.assertLogs(level="DEBUG") as log:
        jit(lambda x: x + 1)(1)
      self.assertFalse(msg_exists_in_logs(msg, log.records, logging.WARNING))

  def test_persistent_cache_miss_logging_with_explain(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      with (
          config.explain_cache_misses(True),
          config.compilation_cache_dir(tmp_dir),
      ):
        # omitting writing to cache because compilation is too fast
        with config.persistent_cache_min_compile_time_secs(1e5):
          with self.assertLogs(level="DEBUG") as log:
            jit(lambda x: x + 1)(1)
          msg1 = "Not writing persistent cache entry"
          msg2 = "because it took <"
          self.assertTrue(
              msg_exists_in_logs(msg1, log.records, logging.WARNING)
          )
          self.assertTrue(
              msg_exists_in_logs(msg2, log.records, logging.WARNING)
          )

        # omitting writing to cache because binary is too small
        with config.persistent_cache_min_entry_size_bytes(int(1e9)):
          with self.assertLogs(level="DEBUG") as log:
            jit(lambda x: x + 2)(1)
        msg1 = "Not writing persistent cache entry"
        msg2 = "is less than threshold"
        self.assertTrue(msg_exists_in_logs(msg1, log.records, logging.WARNING))
        self.assertTrue(msg_exists_in_logs(msg2, log.records, logging.WARNING))

        # successful cache write
        with config.persistent_cache_min_entry_size_bytes(1):
          with self.assertLogs(level="DEBUG") as log:
            jit(lambda x: x**2)(1)
          msg = "to persistent compilation cache with key"
          self.assertTrue(msg_exists_in_logs(msg, log.records, logging.WARNING))

  def test_persistent_cache_miss_logging_with_no_explain(self):
    # test that cache failure messages do not get logged in WARNING
    with (
        config.explain_cache_misses(False),
        config.compilation_cache_dir("jax-cache"),
    ):
      # omitting writing to cache because compilation is too fast
      with config.persistent_cache_min_compile_time_secs(1e3):
        with self.assertLogs(level="DEBUG") as log:
          jit(lambda x: x + 1)(1)
        msg1, msg2 = "Not writing persistent cache entry", "because it took <"
        self.assertFalse(msg_exists_in_logs(msg1, log.records, logging.WARNING))
        self.assertFalse(msg_exists_in_logs(msg2, log.records, logging.WARNING))

      # omitting writing to cache because binary is too small
      with config.persistent_cache_min_entry_size_bytes(int(1e9)):
        with self.assertLogs(level="DEBUG") as log:
          jit(lambda x: x + 2)(1)
      msg1 = "Not writing persistent cache entry"
      msg2 = "is less than threshold"
      self.assertFalse(msg_exists_in_logs(msg1, log.records, logging.WARNING))
      self.assertFalse(msg_exists_in_logs(msg2, log.records, logging.WARNING))

      # successful cache write
      with config.persistent_cache_min_entry_size_bytes(1):
        with self.assertLogs(level="DEBUG") as log:
          jit(lambda x: x**2)(1)
      msg = "to persistent compilation cache with key"
      self.assertFalse(msg_exists_in_logs(msg, log.records, logging.WARNING))

  @parameterized.parameters(0, 1)
  def test_cache_write_with_process_restriction(self, process_id):
    with (
      config.persistent_cache_min_compile_time_secs(0),
      config.persistent_cache_min_entry_size_bytes(0),
      mock.patch.object(distributed.global_state, "process_id", process_id),
    ):
      jit(lambda x: x + 1)(1)

      files_in_directory = count_cache_items()
      if process_id == 0:
        self.assertEqual(files_in_directory, 1)
      elif process_id == 1:
        self.assertEqual(files_in_directory, 0)

  def test_processes_requesting_programs_in_opposite_orders_agree_each(self):
    # Two programs of one module name, one held in one process's cache alone
    # and the other in both, which the two processes of a multi-process program
    # request at once in opposite orders (each on threads, as a step's programs
    # are compiled): each process states its vote on a program before it reads
    # its peer's, in the program's own round, so both read the one both hold
    # and both compile the other.
    def step(x):
      return x + 1
    first = jit(step).lower(1.).compiler_ir()
    def step(x):  # noqa: F811
      return x * 2
    second = jit(step).lower(1.).compiler_ir()
    devices = xc.DeviceList(tuple(jax.local_devices()))
    programs = {"first": compiler._program(first, devices),
                "second": compiler._program(second, devices)}
    self.assertNotEqual(programs["first"], programs["second"])

    stated, changed = {}, threading.Condition()

    class Client:  # one process's distributed client, over the one store

      def key_value_set(self, key, value):
        with changed:
          stated[key] = value
          changed.notify_all()

      def blocking_key_value_get(self, key, timeout_ms):
        with changed:
          changed.wait_for(lambda: key in stated, timeout_ms / 1000)
          return stated[key]

      def key_value_delete(self, key):
        with changed:
          stated.pop(key, None)

    holds = {0: {"first", "second"}, 1: {"second"}}
    orders = {0: ("first", "second"), 1: ("second", "first")}
    read = {}

    def request(process_id, client, occurrences, name):
      agreement = compiler._Agreement(
          client, process_id, (0, 1), programs[name], occurrences)
      read[process_id, name] = agreement.holding(
          "jit_step", "read", f"jit_step-{name}", name in holds[process_id])

    threads = []
    for process_id in (0, 1):
      client, occurrences = Client(), compiler._Occurrences()
      for name in orders[process_id]:
        threads.append(threading.Thread(
            target=request, args=(process_id, client, occurrences, name)))
        threads[-1].start()
    for thread in threads:
      thread.join()
    self.assertEqual(read, {(0, "first"): False, (1, "first"): False,
                            (0, "second"): True, (1, "second"): True})

  def test_backend_serialization_deserialization(self):
    backend = xla_bridge.get_backend()
    executable = (
        jax.jit(lambda x, y: x + y)
        .lower(np.array(1.), np.array(1.))
        .compile()
        .runtime_executable()
    )
    serialized_executable = backend.serialize_executable(executable)
    deserialized_executable = backend.deserialize_executable(
        serialized_executable,
        xc.DeviceList(tuple(jax.local_devices(backend=backend))), None)
    self.assertEqual(
        executable.fingerprint, deserialized_executable.fingerprint)

  def test_persistent_cache_enable_xla_caches(self):
    s = os.sep
    with config.compilation_cache_dir("jax-cache"):
      with config.persistent_cache_enable_xla_caches("none"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, "")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir, "")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_experimental_autotune_cache_mode, xc.AutotuneCacheMode.UPDATE)
      with config.persistent_cache_enable_xla_caches("all"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, f"jax-cache{s}xla_gpu_kernel_cache_file")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir, f"jax-cache{s}xla_gpu_per_fusion_autotune_cache_dir")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_experimental_autotune_cache_mode, xc.AutotuneCacheMode.UPDATE)
      with config.persistent_cache_enable_xla_caches("xla_gpu_kernel_cache_file"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, f"jax-cache{s}xla_gpu_kernel_cache_file")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir, "")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_experimental_autotune_cache_mode, xc.AutotuneCacheMode.UPDATE)
      with config.persistent_cache_enable_xla_caches("xla_gpu_per_fusion_autotune_cache_dir"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, "")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir, f"jax-cache{s}xla_gpu_per_fusion_autotune_cache_dir")
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_experimental_autotune_cache_mode, xc.AutotuneCacheMode.UPDATE)

  @jtu.skip_on_devices("tpu") # TPU backend does not dump on deserialize
  def test_dump_on_cache_hit(self):
    previous_counts = Counter(_counts)
    with (
      config.persistent_cache_min_compile_time_secs(0),
      config.persistent_cache_min_entry_size_bytes(0),
      tempfile.TemporaryDirectory() as dump_dir1,
      tempfile.TemporaryDirectory() as dump_dir2
    ):
      jit(lambda x: x + 1, compiler_options={"xla_dump_to": dump_dir1})(1)
      self.assertEqual(
        _counts["/jax/compilation_cache/cache_hits"],
        previous_counts["/jax/compilation_cache/cache_hits"],
      )
      jit(lambda x: x + 1, compiler_options={"xla_dump_to": dump_dir2, "xla_dump_hlo_as_proto": True, "xla_dump_hlo_as_text": True})(1)
      self.assertEqual(
          _counts["/jax/compilation_cache/cache_hits"],
          previous_counts["/jax/compilation_cache/cache_hits"] + 1,
      1)
      dump1_files = glob.glob(os.path.join(dump_dir1, "*after_optimizations.txt"))
      dump2_files = glob.glob(os.path.join(dump_dir2, "*after_optimizations.txt"))
      self.assertEqual(len(dump1_files), 1)
      self.assertEqual(len(dump2_files), 1)
      with (open(dump1_files[0]) as file1, open(dump2_files[0]) as file2):
        hlo1_clean, configs1 = extract_and_normalize_backend_configs(
            file1.read()
        )
        hlo2_clean, configs2 = extract_and_normalize_backend_configs(
            file2.read()
        )
        self.assertEqual(hlo1_clean, hlo2_clean)
        self.assertEqual(configs1, configs2)
      dump2_pbs = glob.glob(os.path.join(dump_dir2, "*after_optimizations.hlo.pb"))
      self.assertEqual(len(dump2_pbs), 1)

  def test_verification_cache(self):
    base_cache = InMemoryCache()
    v_cache = cc.VerificationCache(base_cache)

    key = "test_key"
    executable = b"test_executable"
    val1 = cc.compress_executable(cc.combine_executable_and_time(executable, 100))

    v_cache.put(key, val1)
    self.assertEqual(v_cache.get(key), val1)

    # Equivalent content with different timestamp should also be ok.
    v_cache.clear()
    self.assertIsNone(v_cache.get(key))
    val1_diff_time = cc.compress_executable(
        cc.combine_executable_and_time(executable, 200)
    )
    v_cache.put(key, val1_diff_time)
    self.assertEqual(v_cache.get(key), val1_diff_time)

    # Different content should raise.
    v_cache.clear()
    self.assertIsNone(v_cache.get(key))
    base_cache.put(
        key,
        cc.compress_executable(
            cc.combine_executable_and_time(b"different", 300)
        ),
    )

    with self.assertRaisesRegex(
        RuntimeError, "Persistent compilation cache inconsistency"
    ):
      v_cache.put(key, val1)

  def test_get_file_cache(self):
    with tempfile.TemporaryDirectory() as cache_dir:
      with config.compilation_cache_check_contents(False):
        cache, _ = cc.get_file_cache(cache_dir)
        self.assertNotIsInstance(cache, cc.VerificationCache)
        self.assertIsInstance(cache, CacheInterface)

      with config.compilation_cache_check_contents(True):
        cache, _ = cc.get_file_cache(cache_dir)
        self.assertIsInstance(cache, cc.VerificationCache)

  @parameterized.named_parameters(
      ("unsupported_serialization", "tpu", False, "pjrt_ifrt"),
      ("unsupported_runtime", "tpu", True, "unsupported_runtime"),
      ("unsupported_platform", "other", True, "pjrt_ifrt"),
  )
  def test_is_cache_used_per_backend(
      self,
      unsupported_platform,
      supports_executable_serialization,
      runtime_type,
  ):
    supported_backend = mock.Mock(
        platform="cpu",
        supports_executable_serialization=True,
        runtime_type="pjrt_ifrt",
    )
    unsupported_backend = mock.Mock(
        platform=unsupported_platform,
        supports_executable_serialization=supports_executable_serialization,
        runtime_type=runtime_type,
    )
    with mock.patch.object(
        cc, "_UNSUPPORTED_RUNTIMES", {"unsupported_runtime"}
    ):
      # Supported backend first must not latch cache use for unsupported ones.
      self.assertTrue(cc.is_cache_used(supported_backend))
      self.assertFalse(cc.is_cache_used(unsupported_backend))

      # Unsupported backend first must not latch cache off for supported ones.
      cc.reset_cache()
      before_count = _counts["/jax/compilation_cache/tasks_using_cache"]
      self.assertFalse(cc.is_cache_used(unsupported_backend))
      self.assertEqual(
          _counts["/jax/compilation_cache/tasks_using_cache"], before_count
      )
      self.assertTrue(cc.is_cache_used(supported_backend))
      self.assertEqual(
          _counts["/jax/compilation_cache/tasks_using_cache"], before_count + 1
      )
      self.assertTrue(cc.is_cache_used(supported_backend))
      self.assertEqual(
          _counts["/jax/compilation_cache/tasks_using_cache"], before_count + 1
      )

  def test_is_cache_used_dynamic_disable(self):
    backend = mock.Mock(
        platform="cpu",
        supports_executable_serialization=True,
        runtime_type="pjrt_ifrt",
    )
    self.assertTrue(cc.is_cache_used(backend))
    with config.enable_compilation_cache(False):
      self.assertFalse(cc.is_cache_used(backend))
    self.assertTrue(cc.is_cache_used(backend))


@jtu.with_config(
    jax_enable_compilation_cache=False,
    jax_persistent_cache_min_compile_time_secs=0,
    jax_persistent_cache_min_entry_size_bytes=0,
)
class CompilationCacheDisabledTest(CompilationCacheTestCase):
  # If the cache is disabled, there should be no files in the cache directory.
  # A call to set_cache_dir() does not affect this.
  def test_jit(self):
    # Sequence of flag settings for config.jax_enable_compilation_cache:
    # 1. Flag is disabled by @jtu.with_config() above.
    # 2. Flag is enabled by JaxTestCase for some test configs
    #    (see test_util.py).
    # We need the flag disabled for this test, so disable it below.
    with config.enable_compilation_cache(False):
      f = jit(lambda x: x * x)
      f(1)
      self.assertEqual(count_cache_items(), 0)

  def test_tasks_disable_cache_metric(self):
    with config.enable_compilation_cache(False):
      count_before_first_use = _counts[
          "/jax/compilation_cache/task_disabled_cache"]
      jit(lambda x: x + 1)(1)
      count_after_first_use = _counts[
          "/jax/compilation_cache/task_disabled_cache"]
      self.assertEqual(count_after_first_use - count_before_first_use, 1)

      # Verify that the count is incremented only once per task.
      jit(lambda x: x + 3)(3)
      count_after_second_use = _counts[
          "/jax/compilation_cache/task_disabled_cache"]
      self.assertEqual(count_after_second_use, count_after_first_use)

  def test_persistent_cache_enable_xla_caches_disabled(self):
    with config.enable_compilation_cache(False):
      compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
      )
      self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, "")
      self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir, "")
      self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_experimental_autotune_cache_mode, xc.AutotuneCacheMode.UPDATE)

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
