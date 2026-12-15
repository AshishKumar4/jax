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

import dataclasses
import json

from absl.testing import absltest
import jax
from jax._src import test_util as jtu
from jax._src.pallas.mosaic_gpu import lowering_provider
from jax._src.lib.mlir import ir
import jax.experimental.mosaic.gpu as mgpu
from jax.experimental.mosaic.gpu import core as mgpu_core
from jax.experimental.mosaic.gpu import lowering_inputs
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


class _Storing:
  """A provider holding nothing back: every kernel lowered afresh, each artifact
  kept in order."""

  def __init__(self):
    self.stored: list[bytes] = []

  def lookup(self, request):
    del request
    return None

  def store(self, request, artifact):
    del request
    self.stored.append(artifact)


def _kernel(scale: float):
  @plgpu.kernel(out_type=jax.ShapeDtypeStruct((128,), jnp.float32),
                kernel_name="scaled")
  def kernel(x_ref, o_ref):
    o_ref[...] = x_ref[...] * scale
  return kernel


def _located_kernel(file_name: str):
  """A kernel whose one inline operation is made under a location naming
  `file_name`, as an inline builder may make it."""
  @plgpu.kernel(out_type=jax.ShapeDtypeStruct((), jnp.float32),
                kernel_name="located")
  def kernel(x_ref, o_ref):
    del x_ref

    @plgpu.inline_mgpu(return_type=plgpu.ShapeDtypeStruct(
        (), jnp.float32, layout=plgpu.Layout.WG_SPLAT(())))
    def two(_):
      with ir.Location.file(file_name, 7, 1):
        value = mgpu.c(2.0, ir.F32Type.get())
      return mgpu.FragmentedArray.splat(value, ())

    o_ref[...] = two()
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

  def test_a_request_states_the_shared_memory_bound_its_lowering_reads(self):
    # A worker lowering under another process's inputs (`using`) reads their
    # bound, not its own process's: its request states the one it reads.
    _lowered(_kernel(2.0))
    (request,) = self.provider.lookups
    self.assertIsNone(request.inputs.smem_size_bound)
    held = dataclasses.replace(request.inputs, smem_size_bound=100_000)
    with lowering_inputs.using(held):
      _lowered(_kernel(2.0))
    self.assertEqual(self.provider.lookups[1].inputs.smem_size_bound, 100_000)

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

  def test_one_kernel_in_two_programs_is_one_kernel(self):
    storing = _Storing()
    lowering_provider.set_provider(storing)
    _lowered(_kernel(2.0))
    with jax.named_scope("transpose(jvp(step))"):
      _lowered(jax.jit(lambda x: jnp.sin(_kernel(2.0)(x))))
    _lowered(_kernel(3.0))
    alone, within, other = (
        lowering_provider.deserialized(artifact).serialized
        for artifact in storing.stored)
    self.assertEqual(alone.kernel_id, within.kernel_id)
    self.assertNotEqual(alone.kernel_id, other.kernel_id)
    # Its bytes, which name it, hold no source location.
    text = mgpu_core.deserialized(alone.module_asm).operation.get_asm(
        enable_debug_info=True)
    self.assertNotIn(".py", text)
    self.assertNotIn("step", text)

  def test_one_inline_operation_at_two_files_is_one_kernel(self):
    storing = _Storing()
    lowering_provider.set_provider(storing)
    _lowered(_located_kernel("first_builder.py"))
    _lowered(_located_kernel("second_builder.py"))
    first, second = (lowering_provider.deserialized(artifact).serialized
                     for artifact in storing.stored)
    self.assertEqual(first.kernel_id, second.kernel_id)
    self.assertEqual(first.module_asm, second.module_asm)
    self.assertNotIn(b"builder.py", first.module_asm)

  def test_with_no_provider_none_is_asked(self):
    lowering_provider.set_provider(None)
    _lowered(_kernel(2.0))
    self.assertEmpty(self.provider.lookups)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
