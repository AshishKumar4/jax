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
"""CPU-runnable: a Pallas Triton lowering asked of a provider and handed to it."""

import json
import sys

from absl.testing import absltest
import jax
from jax._src import test_util as jtu
from jax._src.lib.mlir import ir
from jax.experimental import pallas as pl
import jax.numpy as jnp

if sys.platform != "win32":
  from jax._src.pallas.triton import lowering_provider
  from jax.experimental.pallas import triton as plgpu

jax.config.parse_flags_with_absl()


class _Recording:
  """A provider holding each artifact by its kernel's jaxpr, grid mapping and
  target."""

  def __init__(self):
    self.artifacts: dict[tuple, bytes] = {}
    self.lookups: list = []

  @staticmethod
  def key(request):
    return (request.name, str(request.jaxpr), str(request.grid_mapping),
            request.platform, request.compute_capability)

  def lookup(self, request):
    self.lookups.append(request)
    return self.artifacts.get(self.key(request))

  def store(self, request, artifact):
    self.artifacts[self.key(request)] = artifact


def _scaled(scale: float, *, debug: bool = False):
  def kernel(x_ref, o_ref):
    o_ref[...] = x_ref[...] * scale

  return pl.pallas_call(
      kernel, out_shape=jax.ShapeDtypeStruct((128,), jnp.float32),
      compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
      name="scaled", debug=debug,
  )


def _lowered(kernel) -> str:
  device = jax.sharding.AbstractDevice(
      device_kind="NVIDIA H100 80GB HBM3", platform="gpu", num_cores=132,
      compute_capability="9.0",
  )
  mesh = jax.sharding.AbstractMesh((), (), abstract_device=device)
  with jax.sharding.use_abstract_mesh(mesh):
    lowered = jax.jit(kernel).trace(
        jax.ShapeDtypeStruct((128,), jnp.float32)).lower(
            lowering_platforms=("cuda",))
  return lowered.as_text()


@jtu.with_config(jax_traceback_filtering="off")
class LoweringProviderTest(jtu.JaxTestCase):

  def setUp(self):
    if sys.platform == "win32":
      self.skipTest("Pallas Triton is not available on Windows")
    super().setUp()
    self.enter_context(jtu.ignore_warning(
        category=DeprecationWarning,
        message="The Pallas Triton backend is deprecated"))
    self.provider = _Recording()
    previous = lowering_provider.set_provider(self.provider)
    self.addCleanup(lowering_provider.set_provider, previous)

  def test_a_lowering_made_is_handed_over_and_read_back_as_made(self):
    made = _lowered(_scaled(2.0))
    self.assertLen(self.provider.artifacts, 1)
    provided = _lowered(_scaled(2.0))
    self.assertLen(self.provider.lookups, 2)
    # The call made from the artifact is the call made from the fresh lowering.
    self.assertEqual(made, provided)

  def test_a_provided_lowering_is_the_one_the_call_carries(self):
    _lowered(_scaled(2.0))
    (key,) = self.provider.artifacts
    # A lowering of another kernel, provided for this one, is the one its call
    # carries: nothing lowers the kernel afresh past its provider.
    other = _lowered(_scaled(3.0))
    (other_key,) = set(self.provider.artifacts) - {key}
    self.provider.artifacts[key] = self.provider.artifacts[other_key]
    self.assertEqual(_lowered(_scaled(2.0)), other)

  def test_an_artifact_of_no_known_form_is_lowered_afresh_and_replaced(self):
    made = _lowered(_scaled(2.0))
    (key,) = self.provider.artifacts
    _, bytecode = lowering_provider.deserialized(self.provider.artifacts[key])
    for unknown in (b"not an artifact",
                    lowering_provider.serialized((1, 1, 1, 1), bytecode),
                    lowering_provider.serialized((0,), bytecode)):
      self.provider.artifacts[key] = unknown
      self.assertEqual(_lowered(_scaled(2.0)), made)
      self.assertNotEqual(self.provider.artifacts[key], unknown)

  def test_a_debug_lowering_is_never_asked_of_the_provider(self):
    _lowered(_scaled(2.0, debug=True))
    self.assertEmpty(self.provider.lookups)
    self.assertEmpty(self.provider.artifacts)


def _backend_configs(kernel, *shapes) -> list[dict]:
  """The backend configs of the Triton calls `kernel`'s program lowers to, for
  an H100, read off the lowered module (a dictionary, which a custom call
  holds as mhlo.backend_config)."""
  device = jax.sharding.AbstractDevice(
      device_kind="NVIDIA H100 80GB HBM3", platform="gpu", num_cores=132,
      compute_capability="9.0",
  )
  mesh = jax.sharding.AbstractMesh((), (), abstract_device=device)
  with jax.sharding.use_abstract_mesh(mesh):
    module = jax.jit(kernel).trace(*shapes).lower(
        lowering_platforms=("cuda",)).compiler_ir("stablehlo")
  configs = []

  def visit(op):
    if (op.name == "stablehlo.custom_call"
        and "triton" in ir.StringAttr(op.attributes["call_target_name"]).value):
      config = op.attributes["mhlo.backend_config"]
      configs.append({config[i].name: config[i].attr
                      for i in range(len(config))})
    return ir.WalkResult.ADVANCE

  module.operation.walk(visit)
  return configs


@jtu.with_config(jax_traceback_filtering="off")
class CostEstimateTest(jtu.JaxTestCase):

  def setUp(self):
    if sys.platform == "win32":
      self.skipTest("Pallas Triton is not available on Windows")
    super().setUp()
    self.enter_context(jtu.ignore_warning(
        category=DeprecationWarning,
        message="The Pallas Triton backend is deprecated"))

  def test_a_calls_cost_estimate_is_on_its_custom_call_scaled_by_vmap(self):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...] * 2.0

    call = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((128,), jnp.float32),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
        cost_estimate=pl.CostEstimate(
            flops=128, transcendentals=0, bytes_accessed=1024),
    )
    (config,) = _backend_configs(
        call, jax.ShapeDtypeStruct((128,), jnp.float32))
    self.assertEqual(
        json.loads(ir.StringAttr(config["cost_estimate_json"]).value),
        dict(flops=128, transcendentals=0, bytes_accessed=1024,
             remote_bytes_transferred=0))
    (batched,) = _backend_configs(
        jax.vmap(call), jax.ShapeDtypeStruct((3, 128), jnp.float32))
    self.assertEqual(
        json.loads(ir.StringAttr(batched["cost_estimate_json"]).value)["flops"],
        3 * 128)

  def test_a_call_with_no_cost_estimate_states_none(self):
    (config,) = _backend_configs(
        _scaled(2.0), jax.ShapeDtypeStruct((128,), jnp.float32))
    self.assertNotIn("cost_estimate_json", config)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
