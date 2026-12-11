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
"""CPU-runnable: a Mosaic GPU lowering asked of a provider and handed to it."""

import json

from absl.testing import absltest
import jax
from jax._src import test_util as jtu
from jax._src.pallas.mosaic_gpu import lowering_provider
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp

jax.config.parse_flags_with_absl()


class _Recording:
  """A provider holding each artifact by its kernel's name and shapes."""

  def __init__(self):
    self.artifacts: dict[tuple, bytes] = {}
    self.lookups: list[lowering_provider.Request] = []

  @staticmethod
  def key(request):
    return (request.name, request.in_shapes, request.out_shapes,
            request.inputs.arch)

  def lookup(self, request):
    self.lookups.append(request)
    return self.artifacts.get(self.key(request))

  def store(self, request, artifact):
    self.artifacts[self.key(request)] = artifact


def _kernel(scale: float):
  @plgpu.kernel(out_type=jax.ShapeDtypeStruct((128,), jnp.float32),
                kernel_name="scaled")
  def kernel(x_ref, o_ref):
    o_ref[...] = x_ref[...] * scale
  return kernel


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


class LoweringProviderTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    self.provider = _Recording()
    previous = lowering_provider.set_provider(self.provider)
    self.addCleanup(lowering_provider.set_provider, previous)

  def test_a_lowering_made_is_handed_over_and_read_back_as_made(self):
    made = _lowered(_kernel(2.0))
    self.assertLen(self.provider.artifacts, 1)
    provided = _lowered(_kernel(2.0))
    self.assertLen(self.provider.lookups, 2)
    # The call made from the artifact is the call made from the fresh lowering.
    self.assertEqual(made, provided)

  def test_an_artifact_of_no_known_form_is_lowered_afresh_and_replaced(self):
    made = _lowered(_kernel(2.0))
    (key,) = self.provider.artifacts
    self.provider.artifacts[key] = b"not an artifact"
    self.assertEqual(_lowered(_kernel(2.0)), made)
    self.assertNotEqual(self.provider.artifacts[key], b"not an artifact")

  def test_an_artifact_nested_past_the_decoders_depth_is_lowered_afresh(self):
    made = _lowered(_kernel(2.0))
    (key,) = self.provider.artifacts
    self.provider.artifacts[key] = b"[" * 100_000 + b"]" * 100_000 + b"\n"
    self.assertEqual(_lowered(_kernel(2.0)), made)

  def test_what_decides_a_lowering_is_the_providers_to_say(self):
    # Two kernels of one name and shapes, keyed alike by this provider, share
    # the first one's lowering: the request holds what tells them apart.
    _lowered(_kernel(2.0))
    _lowered(_kernel(3.0))
    first, second = self.provider.lookups
    self.assertEqual((first.name, second.name), ("scaled", "scaled"))
    self.assertNotEqual(str(first.jaxpr), str(second.jaxpr))

  def test_a_request_states_its_serialization_mode(self):
    _lowered(_kernel(2.0))
    (request,) = self.provider.lookups
    self.assertFalse(request.forward_compatible)

  def test_an_artifact_of_the_other_mode_is_lowered_afresh(self):
    # A provider keying requests without their mode hands back an artifact
    # serialized for forward compatibility: this request lowers afresh.
    _lowered(_kernel(2.0))
    (key,) = self.provider.artifacts
    line, newline, kernel = self.provider.artifacts[key].partition(b"\n")
    header = json.loads(line)
    header["forward_compatible"] = True
    other = json.dumps(header, sort_keys=True).encode() + newline + kernel
    self.provider.artifacts[key] = other
    _lowered(_kernel(2.0))
    self.assertNotEqual(self.provider.artifacts[key], other)

  def test_an_artifact_round_trips(self):
    _lowered(_kernel(2.0))
    (artifact,) = self.provider.artifacts.values()
    result = lowering_provider.deserialized(artifact)
    self.assertIsNone(result.module)
    self.assertEqual(lowering_provider.serialized(result), artifact)

  def test_with_no_provider_none_is_asked(self):
    lowering_provider.set_provider(None)
    _lowered(_kernel(2.0))
    self.assertEmpty(self.provider.lookups)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
