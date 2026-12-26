# Copyright 2024 The JAX Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from concurrent.futures import ThreadPoolExecutor
import pathlib
import tempfile

from absl.testing import absltest, parameterized
import jax
import jax.profiler
from jax._src import config
from jax._src import test_util as jtu
import jax.numpy as jnp
try:
  from jax._src.lib import mosaic_gpu as mosaic_gpu_lib
  HAS_MOSAIC_GPU = True
except ImportError:
  HAS_MOSAIC_GPU = False
  mosaic_gpu_lib = None
else:
  from jax.experimental.mosaic.gpu import profiler

# ruff: noqa: F405
config.parse_flags_with_absl()


def _assert_trace_has_device_events(testcase, trace_dir):
  profile_paths = list(pathlib.Path(trace_dir).glob("**/*.xplane.pb"))
  testcase.assertTrue(profile_paths, "No XPlane profile files written")
  event_count = 0
  for profile_path in profile_paths:
    profile = jax.profiler.ProfileData.from_serialized_xspace(
        profile_path.read_bytes())
    event_count += sum(
        len(list(line.events))
        for plane in profile.planes
        if plane.name.startswith("/device:")
        for line in plane.lines)
  testcase.assertGreater(event_count, 0, "No device events found in XPlane")


def _cupti_v2_available():
  return bool(
      mosaic_gpu_lib is not None and
      mosaic_gpu_lib._mosaic_gpu_ext._cupti_v2_available())


class ProfilerErrorsTest(absltest.TestCase):

  def test_get_timings_requires_an_active_measurement(self):
    if not HAS_MOSAIC_GPU:
      self.skipTest("jaxlib built without Mosaic GPU")
    ext = mosaic_gpu_lib._mosaic_gpu_ext
    with self.assertRaises(ext.MosaicGpuError):
      ext._cupti_get_timings()


@jtu.thread_unsafe_test_class()
class ProfilerCuptiTest(parameterized.TestCase):

  def setUp(self):
    if jtu.test_device_matches(["rocm"]):
      self.skipTest("Mosaic GPU is not supported on ROCm.")
    if not HAS_MOSAIC_GPU:
      self.skipTest("jaxlib built without Mosaic GPU")
    if (not jtu.test_device_matches(["cuda"])):
      self.skipTest("Only works on NVIDIA GPUs")
    super().setUp()
    self.x = jnp.arange(1024 * 1024)
    self.f = lambda x: 2*x

  def test_measure_cupti_explicit(self):
    _, runtime_ms = profiler.measure(self.f)(self.x)
    self.assertIsInstance(runtime_ms, float)

  def test_measure_per_kernel(self):
    _, runtimes_ms = profiler.measure(self.f, aggregate=False)(self.x)
    for item in runtimes_ms:
      self.assertIsInstance(item, tuple)
      self.assertEqual(len(item), 2)
      name, runtime_ms = item
      self.assertIsInstance(name, str)
      self.assertIsInstance(runtime_ms, float)

  def test_measure_cupti_repeated(self):
    f_profiled = profiler.measure(self.f)
    n = 3
    timings = [f_profiled(self.x)[1] for _ in range(n)]
    for item in timings:
      self.assertIsInstance(item, float)

  def test_tokamax_cupti_xprof_ordering(self):
    """Covers Tokamax's CUPTI/XProf ordering.

    See Tokamax's compile benchmark test:
    https://github.com/openxla/tokamax/blob/1eecca42fecde67217995126f6e7c45a5607dcf9/tokamax/_src/benchmarking_test.py#L144-L165
    """
    if not _cupti_v2_available():
      self.skipTest("CUPTI V2 multi-subscriber APIs are unavailable")

    f = jax.jit(lambda x: jnp.sin(x) ** 2 + 10.0)
    x = jnp.ones((512, 512), dtype=jnp.float32)
    timer = profiler.Cupti(finalize=False).measure(f)

    def run_mosaic():
      result, runtime_ms = timer(x)
      jax.block_until_ready(result)
      self.assertIsInstance(runtime_ms, float)
      self.assertGreater(runtime_ms, 0.0)

    run_mosaic()
    run_mosaic()
    with tempfile.TemporaryDirectory() as trace_dir:
      with jax.profiler.trace(trace_dir):
        jax.block_until_ready(f(x))
      _assert_trace_has_device_events(self, trace_dir)
    run_mosaic()
    run_mosaic()

  def test_default_mosaic_cupti_then_jax_trace_uses_v2(self):
    if not _cupti_v2_available():
      self.skipTest("CUPTI V2 multi-subscriber APIs are unavailable")

    f = jax.jit(lambda x: jnp.sin(x) ** 2 + 10.0)
    x = jnp.ones((512, 512), dtype=jnp.float32)
    result, runtime_ms = profiler.Cupti(finalize=True).measure(f)(x)
    jax.block_until_ready(result)
    self.assertIsInstance(runtime_ms, float)
    self.assertGreater(runtime_ms, 0.0)

    with tempfile.TemporaryDirectory() as trace_dir:
      with jax.profiler.trace(trace_dir):
        jax.block_until_ready(f(x))
      _assert_trace_has_device_events(self, trace_dir)

  def test_mosaic_cupti_inside_jax_trace_uses_v2(self):
    if not _cupti_v2_available():
      self.skipTest("CUPTI V2 multi-subscriber APIs are unavailable")

    f = jax.jit(lambda x: x @ x)
    x = jnp.ones((512, 512), dtype=jnp.float32)
    with tempfile.TemporaryDirectory() as trace_dir:
      with jax.profiler.trace(trace_dir):
        result, runtime_ms = profiler.Cupti(finalize=False).measure(f)(x)
        jax.block_until_ready(result)
      _assert_trace_has_device_events(self, trace_dir)
    self.assertIsInstance(runtime_ms, float)
    self.assertGreater(runtime_ms, 0.0)

  def test_measure_repeated_interleaved(self):
    # test that kernels run outside of measure() are not captured
    _, timings = profiler.measure(self.f, aggregate=False)(self.x)
    self.assertEqual(len(timings), 1)
    self.f(self.x)
    _, timings = profiler.measure(self.f, aggregate=False)(self.x)
    self.assertEqual(len(timings), 1)

  def test_iterations(self):
    _, timings = profiler.measure(
        self.f, aggregate=False, iterations=10
    )(self.x)
    self.assertEqual(len(timings), 10)
    self.assertTrue(
        all(
            isinstance(n, str) and isinstance(t, float)
            for iter_timings in timings
            for n, t in iter_timings
        )
    )
    _, timings = profiler.measure(
        self.f, aggregate=True, iterations=5
    )(self.x)
    self.assertEqual(len(timings), 5)
    self.assertTrue(all(isinstance(t, float) for t in timings))

  @parameterized.parameters(False, True)
  def test_finalize_during_a_later_measurement(self, finalize):
    # The first timer exits while the next reader owns the subscription. Run
    # the host callback eagerly so it can rendezvous inside the native window.
    first = profiler.Cupti(finalize=False).measure(self.f)
    with ThreadPoolExecutor(max_workers=1) as earlier, jax.disable_jit():
      earlier.submit(first, self.x).result()
      warm = True

      def measured(x):
        nonlocal warm
        if warm:
          warm = False
          return x
        earlier.submit(profiler.Cupti.finalize_process).result()
        # A pending detach must not free the current reader's subscription.
        with self.assertRaises(mosaic_gpu_lib._mosaic_gpu_ext.MosaicGpuError):
          profiler.measure(self.f)(x)
        return self.f(x)

      result, elapsed = profiler.Cupti(finalize=finalize).measure(measured)(self.x)
    self.assertGreater(elapsed, 0.0)
    self.assertTrue(jnp.array_equal(result, self.f(self.x)))
    _, following = profiler.measure(self.f)(self.x)
    self.assertGreater(following, 0.0)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
