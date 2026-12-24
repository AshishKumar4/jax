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

"""The processes of a multi-process program agree their persistent-cache reads."""

import collections
import concurrent.futures
import functools
import os
import shutil
import tempfile
import threading
from unittest import mock

from absl.testing import parameterized
import jax
from jax._src import compilation_cache
from jax._src import compiler
from jax._src import distributed
from jax._src import monitoring
from jax._src import test_multiprocess as jt_multiprocess
import numpy as np


def _step(less=1):
  """A new function of one program each call, `less` taken off a vector: its
  lowerings are distinct modules of one IR, so each reaches the compiler as a
  request of its own."""
  def step(x):
    return x - less
  return step


class CacheReadAgreementTest(jt_multiprocess.MultiProcessTest):

  def setUp(self):
    super().setUp()
    self.events = collections.Counter()

    def count(event, **_):
      self.events[event] += 1

    monitoring.register_event_listener(count)
    self.addCleanup(monitoring.unregister_event_listener, count)
    self.directory = self.enterContext(tempfile.TemporaryDirectory())
    compilation_cache.reset_cache()
    self.addCleanup(compilation_cache.reset_cache)
    self.addCleanup(jax.clear_caches)
    # Set for the process, as the threads compiling at once read them.
    self.configure(
        jax_compilation_cache_dir=self.directory,
        jax_persistent_cache_min_compile_time_secs=0,
        jax_persistent_cache_min_entry_size_bytes=0,
        jax_agree_cache_reads_between_hosts=True,
        jax_agree_cache_reads_between_hosts_timeout_ms=60_000)

  def configure(self, **values):
    """`values` set as the process's config until the test ends."""
    for name, value in values.items():
      self.addCleanup(jax.config.update, name, getattr(jax.config, name))
      jax.config.update(name, value)

  def compiled(self, programs):
    """`programs`, functions of one vector sharded over every process's
    devices, compiled at once, each on a thread of its own."""
    mesh = jax.make_mesh((jax.device_count(),), ("x",))
    vector = jax.ShapeDtypeStruct(
        (4 * jax.device_count(),), np.float32,
        sharding=jax.NamedSharding(mesh, jax.P("x")))
    with concurrent.futures.ThreadPoolExecutor(len(programs)) as pool:
      return list(pool.map(
          lambda program: jax.jit(program).lower(vector).compile(), programs))

  def assertSteps(self, compiled, less=1):
    """Every process runs `compiled`, a `_step`, to what it computes."""
    ones = np.ones((4 * jax.device_count(),), np.float32)
    mesh = jax.make_mesh((jax.device_count(),), ("x",))
    vector = jax.make_array_from_callback(
        ones.shape, jax.NamedSharding(mesh, jax.P("x")), lambda at: ones[at])
    for shard in compiled(vector).addressable_shards:
      np.testing.assert_array_equal(shard.data, ones[shard.index] - less)

  def unvoted(self):
    """The votes of every process still in the coordination service's store,
    once every process is done voting."""
    client = distributed.global_state.client
    client.wait_at_barrier(f"{self._testMethodName}_voted", 60_000)
    return client.key_value_dir_get("jax_cache_votes/")

  def test_programs_requested_in_opposite_orders_are_read_where_all_hold_them(self):
    # Two programs of one module name, held in both processes' caches and in
    # process 0's alone, which the processes request at once in opposite
    # orders: both read the one both hold, both compile the other, and every
    # round is deleted once both read it.
    def step(x):
      return x + 1
    first = step

    def step(x):  # noqa: F811
      return x * 2
    second = step

    # Process 0 alone writes its cache: process 1 takes the first program's
    # entries from process 0's directory, and holds the second's nowhere.
    self.compiled([first])
    client = distributed.global_state.client
    if jax.process_index() == 0:
      client.key_value_set(f"{self._testMethodName}_dir", self.directory)
    client.wait_at_barrier(f"{self._testMethodName}_written", 60_000)
    if jax.process_index() == 1:
      written = client.blocking_key_value_get(
          f"{self._testMethodName}_dir", 60_000)
      for name in os.listdir(written):
        if os.path.isfile(entry := os.path.join(written, name)):
          shutil.copy(entry, self.directory)
    self.compiled([second])
    jax.clear_caches()
    self.events.clear()

    self.compiled([first, second] if jax.process_index() == 0
                  else [second, first])
    self.assertEqual(self.events["/jax/compilation_cache/cache_hits"], 1)
    self.assertEqual(
        self.events["/jax/compilation_cache/cache_reads_declined"],
        1 if jax.process_index() == 0 else 0)
    self.assertEqual(self.unvoted(), [])

  @parameterized.named_parameters(
      ("_plain", False, False), ("_expecting_pgle", True, False),
      ("_sharing", False, True))
  def test_a_read_that_fails_on_one_process_is_raised_on_every_process(
      self, expect_pgle, sharing):
    # Process 1's entry of a program process 0 holds is a directory, which its
    # read fails on, and JAX is asked to raise that: it raises its failure and
    # process 0 raises too, once both voted, and every round is deleted. So
    # too where a PGLE-optimized entry is expected and only the first pass's
    # is there, and where they share binaries, not asked to agree their reads.
    # The entry mended, both compile what they ask for again.
    self.configure(
        jax_compilation_cache_expect_pgle=expect_pgle,
        jax_agree_cache_reads_between_hosts=not sharing,
        jax_share_binary_between_hosts=sharing,
        jax_share_binary_between_hosts_timeout_ms=60_000)
    program = _step()
    self.compiled([program])
    client = distributed.global_state.client
    if jax.process_index() == 0:
      client.key_value_set(f"{self._testMethodName}_entries",
                           "/".join(os.listdir(self.directory)))
    else:
      entries = client.blocking_key_value_get(
          f"{self._testMethodName}_entries", 60_000)
      for name in entries.split("/"):
        os.mkdir(os.path.join(self.directory, name))
    jax.clear_caches()

    self.configure(jax_raise_persistent_cache_errors=True)
    with self.assertRaises(
        RuntimeError if jax.process_index() == 0 else IsADirectoryError):
      self.compiled([program])
    if jax.process_index() == 1:
      for name in entries.split("/"):
        os.rmdir(os.path.join(self.directory, name))
    self.assertLen(self.compiled([program]), 1)
    self.assertEqual(self.unvoted(), [])

  def test_a_shared_compile_that_fails_is_raised_on_every_process_and_asked_again(self):
    # Process 0 compiles for both and fails to write its cache, which JAX is
    # asked to raise: both raise. The write mended, a second request has
    # process 0 compile the program for both, and a third compiles nothing. Its
    # program is its own: a process holds what it shares as long as it runs.
    self.configure(
        jax_share_binary_between_hosts=True,
        jax_share_binary_between_hosts_timeout_ms=60_000,
        jax_raise_persistent_cache_errors=True)
    with (mock.patch.object(compilation_cache, "put_executable_and_time",
                            side_effect=OSError("no space left on device")),
          self.assertRaises(OSError if jax.process_index() == 0
                            else RuntimeError)):
      self.compiled([_step(less=2)])
    with mock.patch.object(
        compiler, "backend_compile_and_load",
        wraps=compiler.backend_compile_and_load) as compiles:
      for _ in range(2):
        step, = self.compiled([_step(less=2)])
        self.assertSteps(step, less=2)
        jax.clear_caches()
    self.assertEqual(compiles.call_count, int(jax.process_index() == 0))
    self.assertEqual(self.unvoted(), [])

  def test_a_shared_compile_answers_requests_its_peer_makes_at_once(self):
    # One program requested twice, by process 0 in turn, which holds it by its
    # second request, and by process 1 at once, whose first request is kept
    # from loading the binary until its second has ended: the second loads it
    # too, waiting for no answer process 0 never gives.
    self.configure(
        jax_share_binary_between_hosts=True,
        jax_share_binary_between_hosts_timeout_ms=60_000)
    if jax.process_index() == 0:
      steps = [step for _ in range(2) for step in self.compiled([_step()])]
    else:
      share, load = (compiler._compile_and_share_module,
                     compilation_cache.decompress_executable)
      loading, ended = threading.Lock(), threading.Event()

      @functools.wraps(share)
      def requested(*args):
        try:
          return share(*args)
        finally:
          ended.set()

      def held_back(binary):
        if loading.acquire(blocking=False):
          self.assertTrue(ended.wait(90))
        return load(binary)

      with (mock.patch.object(compiler, "_compile_and_share_module", requested),
            mock.patch.object(compilation_cache, "decompress_executable",
                              held_back)):
        steps = self.compiled([_step(), _step()])
    for step in steps:
      self.assertSteps(step)
    self.assertEqual(self.unvoted(), [])

  def test_a_sharing_leader_that_reads_its_disk_answers_its_peers(self):
    # Processes that share binaries agree their reads, asked to or not. Process
    # 0 alone writes its disk, which it reads the program from at every later
    # request, and its peer's holds nothing: it answers each with the binary it
    # compiled, compiling it again once it holds that no more, whose binary its
    # peer loads, whether or not it holds the one before.
    self.configure(
        jax_agree_cache_reads_between_hosts=False,
        jax_share_binary_between_hosts=True,
        jax_share_binary_between_hosts_timeout_ms=60_000)
    with (mock.patch.object(
              compiler, "backend_compile_and_load",
              wraps=compiler.backend_compile_and_load) as compiles,
          mock.patch.object(
              compilation_cache, "decompress_executable",
              wraps=compilation_cache.decompress_executable) as loads):
      for forgetting in ((), (), (0,), (0, 1)):
        if jax.process_index() in forgetting:
          compiler._compile_and_share_module.modules_cache.clear()
        step, = self.compiled([_step(less=3)])
        self.assertSteps(step, less=3)
        jax.clear_caches()
    self.assertEqual(
        (compiles if jax.process_index() == 0 else loads).call_count, 3)
    self.assertEqual(compiles.call_count, 3 * (jax.process_index() == 0))
    self.assertEqual(self.unvoted(), [])

  def test_a_keyless_leader_and_sharing_peers_compile_apart(self):
    # Process 0, which leads a shared compile, has its cache off and keys no
    # program; process 1 keys it. Each requests one program twice at once:
    # every process compiles each request itself, none waiting for a binary
    # its leader never shares, and every round is deleted once both read it.
    self.configure(
        jax_share_binary_between_hosts=True,
        jax_share_binary_between_hosts_timeout_ms=60_000,
        jax_enable_compilation_cache=jax.process_index() != 0)

    compiled = self.compiled([_step(), _step()])
    self.assertLen(compiled, 2)
    self.assertEqual(self.events["/jax/compilation_cache/cache_hits"], 0)
    self.assertEqual(self.unvoted(), [])


if __name__ == "__main__":
  jt_multiprocess.main()
