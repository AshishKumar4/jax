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

"""Tests for the observers called as Pallas kernels are lowered."""

from absl.testing import absltest
import jax
from jax._src import test_util as jtu
from jax._src.pallas import core as pallas_core
from jax.experimental import pallas as pl
import jax.numpy as jnp


def _doubled(x_ref, o_ref):
  o_ref[...] = x_ref[...] * 2


def _call(x, *, name, interpret=False):
  return pl.pallas_call(
      _doubled,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      name=name,
      interpret=interpret,
  )(x)


class LoweringObserverTest(jtu.JaxTestCase):

  def observed(self):
    seen = []
    unregister = pallas_core.register_lowering_observer(
        lambda name, platform: seen.append((name, platform)))
    self.addCleanup(unregister)
    return seen

  def test_an_interpreted_kernel_is_not_observed(self):
    seen = self.observed()
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    jax.jit(lambda x: _call(x, name="doubled", interpret=True)).lower(x)
    self.assertEqual(seen, [])

  def test_each_lowering_of_a_kernel_is_observed_by_its_name(self):
    if not jtu.test_device_matches(["gpu", "tpu"]):
      self.skipTest("kernels are lowered for a backend on GPU and TPU alone")
    seen = self.observed()
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    program = jax.jit(lambda x: _call(x, name="doubled"))
    program.lower(x)
    # A second lowering of the same program, which a lowering cache may serve.
    jax.jit(lambda x: _call(x, name="doubled")).lower(x)
    # A kernel given no name is observed by its kernel function's.
    jax.jit(lambda x: _call(x, name=None)).lower(x)
    platform = jax.devices()[0].platform
    platform = "cuda" if platform == "gpu" else platform
    self.assertEqual(
        seen, [("doubled", platform)] * 2 + [("_doubled", platform)])

  def test_an_unregistered_observer_is_not_called(self):
    seen = []
    unregister = pallas_core.register_lowering_observer(
        lambda name, platform: seen.append(name))
    unregister()
    pallas_core.observe_lowering("doubled", "cuda")
    self.assertEqual(seen, [])


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
