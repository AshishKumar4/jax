# Copyright 2023 The JAX Authors.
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

import concurrent.futures
import hashlib
import os
import re
import sys
import io
import types
import unittest
from unittest import mock
from typing import cast as type_cast

import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pl_triton
from jax._src import cache_key
from jax._src import compiler
from jax._src import config
from jax._src import test_util as jtu
from jax._src import xla_bridge
from jax._src.interpreters import mlir
from jax._src.lib import _jax
from jax._src.lib import xla_client
from jax._src.lib.mlir import ir
from jax._src.mesh import Mesh
from jax._src.partition_spec import PartitionSpec as P
from jax._src.sharding_impls import NamedSharding
from jax._src.custom_partitioning import custom_partitioning


config.parse_flags_with_absl()


class CacheKeyTest(jtu.JaxTestCase):

  def test_serialized_compile_options(self):
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    hash1 = self.get_hashed_value(
        cache_key._hash_serialized_compile_options, compile_options
    )
    debug_options = compile_options.executable_build_options.debug_options
    debug_options.xla_force_host_platform_device_count = 2
    debug_options.xla_dump_to = "foo"
    debug_options.xla_dump_hlo_module_re = "bar"
    debug_options.xla_dump_hlo_pass_re = "baz"
    debug_options.xla_dump_hlo_as_text = True
    debug_options.xla_dump_hlo_as_proto = True
    debug_options.xla_dump_hlo_as_dot = True
    debug_options.xla_dump_hlo_as_url = True
    debug_options.xla_dump_hlo_as_html = True
    debug_options.xla_dump_fusion_visualization = True
    debug_options.xla_dump_hlo_snapshots = True
    debug_options.xla_dump_max_hlo_modules = True
    debug_options.xla_dump_module_metadata = True
    debug_options.xla_dump_compress_protos = True
    debug_options.xla_dump_hlo_as_long_text = True
    debug_options.xla_dump_disable_metadata = True
    debug_options.xla_dump_hlo_pipeline_re = "xyzzy"
    debug_options.xla_gpu_experimental_autotune_cache_mode = 2
    hash2 = self.get_hashed_value(
        cache_key._hash_serialized_compile_options, compile_options
    )
    self.assertEqual(hash1, hash2)

  def test_a_compile_keys_alike_whatever_its_memory_limit(self):
    # The limit stops a compile past it and changes none that finishes; a
    # stopped one is never cached (compiler._finished).
    keyed = []
    for limit in (None, 6 << 30, 12 << 30):
      options = compiler.get_compile_options(num_replicas=1, num_partitions=1)
      if limit is not None:
        options.env_option_overrides = [
            ("xla_gpu_memory_limit_early_exit_bytes", limit)]
      keyed.append(self.get_hashed_value(
          cache_key._hash_serialized_compile_options, options))
    flagged = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    debug_options = flagged.executable_build_options.debug_options
    if not hasattr(debug_options, "xla_gpu_memory_limit_early_exit_bytes"):
      # A stock jaxlib has no such option, and keys its overrides alike.
      self.assertLen(set(keyed), 1)
      self.skipTest("this jaxlib has no GPU memory limit option")
    debug_options.xla_gpu_memory_limit_early_exit_bytes = 3 << 30
    keyed.append(self.get_hashed_value(
        cache_key._hash_serialized_compile_options, flagged))
    self.assertLen(set(keyed), 1)
    flagged_keys = []
    for flags in ("", "--xla_gpu_memory_limit_early_exit_bytes=6442450944"):
      with mock.patch.dict(os.environ, {"XLA_FLAGS": flags}):
        flagged_keys.append(
            self.get_hashed_value(cache_key._hash_xla_flags, []))
    self.assertLen(set(flagged_keys), 1)

  def test_a_compile_requiring_its_autotune_results_keys_as_one_without(self):
    plain = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    required = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    required.env_option_overrides = [
        ("xla_gpu_require_complete_aot_autotune_results", True)]
    self.assertEqual(
        self.get_hashed_value(cache_key._hash_serialized_compile_options, plain),
        self.get_hashed_value(
            cache_key._hash_serialized_compile_options, required),
    )

  @jtu.skip_on_devices("cpu")
  def test_hash_accelerator_devices(self):
    devices = xla_client.DeviceList((jax.local_devices()[0],))

    dev_hash1 = self.get_hashed_value(cache_key._hash_devices, devices)
    dev_hash2 = self.get_hashed_value(cache_key._hash_devices, devices)
    self.assertEqual(dev_hash1, dev_hash2)

    acc_hash1 = self.get_hashed_value(
        cache_key._hash_accelerator_config, devices)
    acc_hash2 = self.get_hashed_value(
        cache_key._hash_accelerator_config, devices)
    self.assertEqual(acc_hash1, acc_hash2)

  def test_hash_platform(self):
    hash1 = self.get_hashed_value(
        cache_key._hash_platform, xla_bridge.get_backend()
    )
    hash2 = self.get_hashed_value(
        cache_key._hash_platform, xla_bridge.get_backend()
    )
    self.assertEqual(hash1, hash2)
    if xla_bridge.get_backend().platform != "cpu":
      cpu_backend = xla_bridge.get_backend("cpu")
      hash3 = self.get_hashed_value(cache_key._hash_platform, cpu_backend)
      self.assertNotEqual(hash1, hash3)

  @jtu.thread_unsafe_test()  # patches the topology and host_cpu for the process
  def test_a_cpu_key_with_no_topology_names_the_host_s_cpu(self):
    # XLA:CPU compiles for the CPU its topology states, which the topology's
    # fingerprint holds; a backend that serves no topology keys a CPU program
    # by the host's CPU, and an accelerator's by its devices alone.
    def no_topology(_):
      raise _jax.JaxRuntimeError("no topology")

    original = (cache_key.xla_client.get_topology_for_devices,
                cache_key.host_cpu)
    cache_key.xla_client.get_topology_for_devices = no_topology
    try:
      for platform_name, differs in (("cpu", True), ("gpu", False)):
        devices = [types.SimpleNamespace(platform=platform_name,
                                         device_kind="kind")]
        hashes = []
        for described in ("vendor_id: AuthenticAMD\nflags: avx2 avx512f",
                          "vendor_id: AuthenticAMD\nflags: avx2"):
          cache_key.host_cpu = lambda described=described: described
          hash_obj = hashlib.sha256()
          cache_key._hash_accelerator_config(hash_obj, devices)
          hashes.append(hash_obj.digest())
        self.assertEqual(hashes[0] != hashes[1], differs, platform_name)
    finally:
      cache_key.xla_client.get_topology_for_devices, cache_key.host_cpu = (
          original)
    if os.path.exists("/proc/cpuinfo"):
      self.assertRegex(cache_key.host_cpu(), "flags: |Features: ")

  @jtu.thread_unsafe_test()  # patches cache_key.jax_version for the process
  def test_a_program_s_key_names_its_jax_build(self):
    # A patch stack's releases over one jaxlib are builds of their own: one's
    # cache entries are not another's to read.
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    original_jax_version = cache_key.jax_version
    keys = []
    try:
      for build in ("0.12.0.1.post13", "0.12.0.1.post14"):
        cache_key.jax_version = lambda build=build: build
        keys.append(cache_key.get(computation, devices, compile_options, backend))
    finally:
      cache_key.jax_version = original_jax_version
    self.assertNotEqual(keys[0], keys[1])
    self.assertEqual(cache_key.jax_version(), jax.__version__)

  def test_hash_string(self):
    hash1 = self.get_hashed_value(cache_key._hash_string, "foo")
    hash2 = self.get_hashed_value(cache_key._hash_string, "bar")
    hash3 = self.get_hashed_value(cache_key._hash_string, "bar")
    self.assertEqual(hash2, hash3)
    self.assertNotEqual(hash1, hash2)

  def test_same_key(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    self.assertEqual(
        cache_key.get(computation, devices, compile_options, backend),
        cache_key.get(computation, devices, compile_options, backend),
    )

  def test_different_key(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options_not_filled = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    compile_options_filled = self.filled_compile_options()
    backend = xla_bridge.get_backend()
    self.assertNotEqual(
        cache_key.get(
            computation, devices, compile_options_not_filled, backend
        ),
        cache_key.get(computation, devices, compile_options_filled, backend),
    )

  @jtu.thread_unsafe_test()
  def test_custom_hook(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    original_custom_hook = cache_key.custom_hook
    cache_key.custom_hook = lambda: "hook1"
    key1 = cache_key.get(computation, devices, compile_options, backend)
    cache_key.custom_hook = lambda: "hook2"
    key2 = cache_key.get(computation, devices, compile_options, backend)
    cache_key.custom_hook = original_custom_hook
    self.assertNotEqual(key1, key2)

  @jtu.thread_unsafe_test()
  def test_a_rebuilt_plugin_keys_its_own_entries(self):
    # A client is keyed by the build of the plugin that made it, as the plugin
    # registered it: two builds of one plugin under one jax and jaxlib key
    # apart, the same build alike, and a client no registration states a build
    # for keys as one with none. Its platform version (the CUDA runtime the
    # plugin loads) and its `platform` ("gpu" for CUDA and ROCm alike) tell no
    # build apart.
    class Client:
      platform = "gpu"
      platform_version = "cuda 12090"

      def devices(self):
        raise RuntimeError("no topology")

    client = Client()

    def platform_hash(build):
      registrations = dict(xla_bridge._backend_factories)
      backends = dict(xla_bridge._backends)
      try:
        if build is not None:
          xla_bridge._backend_factories["fake_plugin"] = (
              xla_bridge.BackendRegistration(lambda: client, 0, build=build))
          xla_bridge._backends["fake_plugin"] = client
        hash_obj = hashlib.sha256()
        cache_key._hash_platform(hash_obj, client)
        return hash_obj.digest()
      finally:
        xla_bridge._backend_factories.clear()
        xla_bridge._backend_factories.update(registrations)
        xla_bridge._backends.clear()
        xla_bridge._backends.update(backends)

    earlier = platform_hash("0.12.0.1.post71")
    self.assertEqual(earlier, platform_hash("0.12.0.1.post71"))
    self.assertNotEqual(earlier, platform_hash("0.12.0.1.post72"))
    self.assertEqual(platform_hash(None), platform_hash(""))

  def test_different_computations(self):
    computation1 = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    computation2 = jax.jit(lambda x, y: x * y).lower(2, 2).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    self.assertNotEqual(
        cache_key.get(computation1, devices, compile_options, backend),
        cache_key.get(computation2, devices, compile_options, backend),
    )

  # TODO(phawkins): this test flakes if test concurrency is enabled.
  @jtu.thread_unsafe_test()
  @jtu.ignore_warning(category=DeprecationWarning,
                      message='`with mesh:` context manager')
  def test_custom_partitioning_ptr_removal(self):
    def _partition(mesh, arg_shapes, result_shape):
      arg_shardings = jax.tree.map(lambda x: x.sharding, arg_shapes)
      result_shardings = NamedSharding(mesh, arg_shapes[0].sharding.spec)
      return mesh, jax.numpy.add, result_shardings, arg_shardings

    def _infer_sharding_from_operands(mesh, arg_shapes, result_shape):
      return NamedSharding(mesh, arg_shapes[0].sharding.spec)

    @custom_partitioning
    def _cp_add(x, y):
      return jax.numpy.add(x, y)

    _cp_add.def_partition(
      infer_sharding_from_operands=_infer_sharding_from_operands,
      partition=_partition,
      sharding_rule='..., ... -> ...')

    devices = np.asarray(jax.devices())
    with Mesh(devices, ('x',)) as m:
      computation = jax.jit(
        _cp_add,
        in_shardings=(NamedSharding(m, P('x')),
                      NamedSharding(m, P('x'))),
                      out_shardings=NamedSharding(m, P('x'))
      ).lower(
        jax.ShapeDtypeStruct([1024], dtype=jax.numpy.float32),
        jax.ShapeDtypeStruct([1024], dtype=jax.numpy.float32),
      ).compiler_ir()
      pattern = (
          r'stablehlo\.custom_call @CustomSPMDPartitioning\('
          r'(.*?)\) \{'
          r'(.*?backend_config\s*=\s*"([^"]*)".*?)'
          r'\}'
      )
      with computation.context:
        updated_module = cache_key._remove_custom_partitioning_callbacks(
            type_cast(ir.Module, computation.operation.clone()),
        )
        bcs = [
            match[2]
            for match in re.findall(pattern, str(updated_module), re.DOTALL)
        ]
        for bc in bcs:
          self.assertEqual(bc, "REMOVED")

      compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
      )
      backend = xla_bridge.get_backend()
      hash_without_callback_ptrs = cache_key.get(
          computation,
          m._internal_device_list,
          compile_options,
          backend,
          ignore_custom_partitioning=True,
      )
      expected_hash = cache_key.get(
          updated_module, m._internal_device_list, compile_options, backend
      )
      self.assertEqual(expected_hash, hash_without_callback_ptrs)

  def test_different_device_assignment(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options_1 = compiler.get_compile_options(
        num_replicas=1, num_partitions=1, device_assignment=np.array([[0]])
    )
    compile_options_2 = compiler.get_compile_options(
        num_replicas=1, num_partitions=1, device_assignment=np.array([[1]])
    )
    backend = xla_bridge.get_backend()
    hash_1 = cache_key.get(computation, devices, compile_options_1, backend)
    hash_2 = cache_key.get(computation, devices, compile_options_2, backend)
    compile_options_2p = compiler.get_compile_options(
        num_replicas=1, num_partitions=2, device_assignment=np.array([[0, 1]])
    )
    if backend.platform in ("gpu", "cpu", "rime_cuda", "rime_host"):
      self.assertEqual(hash_1, hash_2)
      hash_2p = cache_key.get(
          computation, devices, compile_options_2p, backend
      )
      self.assertNotEqual(hash_1, hash_2p)
    else:
      self.assertNotEqual(hash_1, hash_2)

    for platform in ("rime_cuda", "rime_host"):
      rime_backend = types.SimpleNamespace(
          platform=platform,
          platform_version="rime 0.1",
          devices=lambda: (),
      )
      rime_h1 = cache_key.get(computation, devices, compile_options_1, rime_backend)
      rime_h2 = cache_key.get(computation, devices, compile_options_2, rime_backend)
      rime_h2p = cache_key.get(
          computation, devices, compile_options_2p, rime_backend
      )
      self.assertEqual(rime_h1, rime_h2)
      self.assertNotEqual(rime_h1, rime_h2p)

  @parameterized.parameters([False, True])
  @jtu.thread_unsafe_test()  # env vars are not thread-safe
  def test_identical_computations_different_metadata(self, include_metadata):
    f = lambda x, y: lax.mul(lax.add(x, y), 2)
    g = lambda x, y: lax.mul(lax.add(x, y), 2)
    assert id(f) != id(g)
    computation1 = jax.jit(f).lower(1, 1).compiler_ir()
    computation2 = jax.jit(g).lower(2, 3).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    with config.compilation_cache_include_metadata_in_key(include_metadata):
      key1 = cache_key.get(computation1, devices, compile_options, backend)
      key2 = cache_key.get(computation2, devices, compile_options, backend)
    self.assertEqual(include_metadata, key1 != key2)

  def test_a_program_s_key_holds_the_names_it_was_traced_under(self):
    # Its executable's HLO gives them back: one served to a program alike but
    # for a scope's name answered with launches in a scope that program had not.
    def key(scope, traced=1):
      @jax.jit
      def nested(x):
        with jax.named_scope(scope):
          return lax.mul(lax.sin(x), x)

      def f(x):
        for _ in range(traced):
          x = nested(x)
        return x

      devices = xla_client.DeviceList((jax.local_devices()[0],))
      compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1)
      return cache_key.get(jax.jit(f).lower(1.).compiler_ir(), devices,
                           compile_options, xla_bridge.get_backend())

    self.assertEqual(key("kept"), key("kept"))
    self.assertNotEqual(key("kept"), key("renamed"))
    self.assertEqual(key("kept", traced=2), key("kept", traced=2))

  @parameterized.parameters([False, True])
  @jtu.ignore_warning(category=DeprecationWarning,
                      message="The Pallas Triton backend is deprecated")
  def test_identical_pallas_kernels_different_metadata(self, include_metadata):
    if jtu.test_device_matches(["tpu"]):
      compiler_params = None
    elif jtu.test_device_matches(["cuda"]):
      compiler_params = pl_triton.CompilerParams()
    else:
      self.skipTest("Pallas lowers its kernels for TPU and CUDA")

    # Same kernel body at different source lines; same __name__ to avoid kernel_name diff
    def make_caller_a():
      def kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...] + 1.0
      return jax.jit(lambda x: pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          compiler_params=compiler_params)(x))

    def make_caller_b():
      def kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...] + 1.0
      return jax.jit(lambda x: pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          compiler_params=compiler_params)(x))

    x = np.ones((128,), dtype=np.float32)
    computation1 = make_caller_a().lower(x).compiler_ir()
    computation2 = make_caller_b().lower(x).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    with config.compilation_cache_include_metadata_in_key(include_metadata):
      key1 = cache_key.get(computation1, devices, compile_options, backend)
      key2 = cache_key.get(computation2, devices, compile_options, backend)
    self.assertEqual(include_metadata, key1 != key2)

  @parameterized.parameters(("mosaic_gpu_v2", "module", "kernel_hash"),
                            ("__gpu$xla.gpu.triton", "ir", None))
  def test_identical_gpu_kernels_from_two_checkouts_key_alike(
      self, target, field, digest):
    # A Mosaic GPU or Pallas Triton kernel's module is serialized into its
    # custom call with its source locations, and a Mosaic GPU kernel's
    # kernel_hash is that serialization's digest: the same kernel compiled
    # from two checkouts must key alike.
    def program(path):
      with mlir.make_ir_context(), ir.Location.unknown():
        kernel = ir.Module.parse(
            "module {\n"
            "  func.func @kernel() {\n"
            f'    return loc("{path}/src/kernels.py":3:5)\n'
            "  }\n"
            "}\n")
        out = io.BytesIO()
        kernel.operation.write_bytecode(out, desired_version=0)
        body = out.getvalue()
        module = ir.Module.parse(
            "module {\n"
            "  func.func public @main(%arg0: tensor<f32>) -> tensor<f32> {\n"
            f"    %0 = stablehlo.custom_call @{target}(%arg0) "
            "{backend_config = \"\"} : (tensor<f32>) -> tensor<f32>\n"
            "    return %0 : tensor<f32>\n"
            "  }\n"
            "}\n")
        call = module.body.operations[0].regions[0].blocks[0].operations[0]
        config = {field: ir.StringAttr.get(body)}
        if digest is not None:
          config[digest] = ir.StringAttr.get(hashlib.sha256(body).digest())
        call.attributes["mhlo.backend_config"] = ir.DictAttr.get(config)
        return cache_key.ComputationDigests(module, False).keyed

    self.assertEqual(program("/home/ubuntu/s/trees/caea5dc4fa46-1"),
                     program("/home/ubuntu/s/trees/b7bd6a6dbee7-1"))

  def test_a_nested_jit_traced_again_states_its_program_alike(self):
    # A nested jit lowers once per jaxpr traced: a process that traced it again
    # (its trace cache had dropped it) states two alike private functions where
    # another states one, numbered apart. Every process states it alike, or
    # their persistent-cache reads never agree.
    def nested():
      def raw_fields(x):
        return jax.numpy.sin(x) * 2.0
      return jax.jit(raw_fields)

    x = np.zeros((8,), np.float32)

    def program(first, second):
      return jax.jit(
          lambda x: second(first(x)) + first(x)).lower(x).compiler_ir()

    once = nested()
    traced_once = program(once, once)
    traced_twice = program(nested(), nested())

    def private_functions(module):
      return [op for op in module.body.operations
              if "sym_visibility" in op.attributes
              and "private" in str(op.attributes["sym_visibility"])]

    self.assertLen(private_functions(traced_once), 1)
    self.assertLen(private_functions(traced_twice), 2)
    for digest in ("shared", "keyed"):
      self.assertEqual(
          getattr(cache_key.ComputationDigests(traced_once, False), digest),
          getattr(cache_key.ComputationDigests(traced_twice, False), digest))

  def test_programs_calling_their_functions_in_another_order_key_apart(self):
    add = jax.jit(lambda x: x + 1.0)
    scale = jax.jit(lambda x: x * 3.0)
    x = np.zeros((8,), np.float32)
    first = jax.jit(lambda x: add(x) - scale(x)).lower(x).compiler_ir()
    second = jax.jit(lambda x: scale(x) - add(x)).lower(x).compiler_ir()
    self.assertNotEqual(cache_key.ComputationDigests(first, False).shared,
                        cache_key.ComputationDigests(second, False).shared)

  def test_programs_calling_other_declarations_key_apart(self):
    # A declaration is linked by its name: two of one type are two functions.
    def program(second):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @foo(tensor<f32>) -> tensor<f32>
          func.func private @bar(tensor<f32>) -> tensor<f32>
          func.func public @main(%x: tensor<f32>) -> tensor<f32> {{
            %0 = func.call @foo(%x) : (tensor<f32>) -> tensor<f32>
            %1 = func.call @{second}(%0) : (tensor<f32>) -> tensor<f32>
            return %1 : tensor<f32>
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertNotEqual(program("foo"), program("bar"))

  def test_a_nested_module_s_calls_name_its_own_functions(self):
    # The outer private @helper is renamed private.0; the nested module's
    # call of its own @helper is that module's, and stays apart from its
    # own call of its @private.0.
    def program(callee):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @helper(%a: tensor<f32>) -> tensor<f32> {{
            %0 = stablehlo.add %a, %a : tensor<f32>
            return %0 : tensor<f32>
          }}
          func.func public @main(%x: tensor<f32>) -> tensor<f32> {{
            %0 = func.call @helper(%x) : (tensor<f32>) -> tensor<f32>
            return %0 : tensor<f32>
          }}
          module @inner {{
            func.func @helper(%a: tensor<f32>) -> tensor<f32> {{
              %0 = stablehlo.multiply %a, %a : tensor<f32>
              return %0 : tensor<f32>
            }}
            func.func @private.0(%a: tensor<f32>) -> tensor<f32> {{
              %0 = stablehlo.negate %a : tensor<f32>
              return %0 : tensor<f32>
            }}
            func.func @f(%x: tensor<f32>) -> tensor<f32> {{
              %0 = func.call @{callee}(%x) : (tensor<f32>) -> tensor<f32>
              return %0 : tensor<f32>
            }}
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertNotEqual(program("helper"), program("private.0"))

  def test_a_nested_module_naming_a_private_function_keys_as_any(self):
    # A nested module's own attribute names the outer module's function, which
    # is named as any: two names of one program key alike.
    def program(name):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @{name}(%a: tensor<f32>) -> tensor<f32> {{
            %0 = stablehlo.add %a, %a : tensor<f32>
            return %0 : tensor<f32>
          }}
          func.func public @main(%x: tensor<f32>) -> tensor<f32> {{
            %0 = func.call @{name}(%x) : (tensor<f32>) -> tensor<f32>
            return %0 : tensor<f32>
          }}
          module @inner attributes {{test.uses = @{name}}} {{
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertEqual(program("helper"), program("other"))

  def test_a_program_of_complex_constants_states_its_functions_alike(self):
    # A complex constant is an elements attribute the bindings cast to no class
    # of theirs; the functions holding them are named and merged as any.
    def program(name):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @{name}(%a: tensor<complex<f32>>) -> tensor<complex<f32>> {{
            %c = stablehlo.constant dense<(0.0, 1.0)> : tensor<complex<f32>>
            %0 = stablehlo.add %a, %c : tensor<complex<f32>>
            return %0 : tensor<complex<f32>>
          }}
          func.func public @main(%x: tensor<complex<f32>>, %y: tensor<complex<f64>>)
              -> (tensor<complex<f32>>, tensor<complex<f64>>) {{
            %c = stablehlo.constant dense<(2.0, 0.0)> : tensor<complex<f64>>
            %0 = func.call @{name}(%x) : (tensor<complex<f32>>) -> tensor<complex<f32>>
            %1 = stablehlo.multiply %y, %c : tensor<complex<f64>>
            return %0, %1 : tensor<complex<f32>>, tensor<complex<f64>>
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertEqual(program("helper"), program("other"))

  def test_functions_attributes_naming_a_private_function_key_as_any(self):
    # A function's own attributes name a private function too, renamed with it.
    def program(name):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @{name}(%a: tensor<f32>) -> tensor<f32> {{
            %0 = stablehlo.add %a, %a : tensor<f32>
            return %0 : tensor<f32>
          }}
          func.func private @wrapper(%a: tensor<f32>) -> tensor<f32>
              attributes {{test.uses = @{name}}} {{
            return %a : tensor<f32>
          }}
          func.func public @main(%x: tensor<f32>) -> tensor<f32>
              attributes {{test.uses = @{name}}} {{
            %0 = func.call @wrapper(%x) : (tensor<f32>) -> tensor<f32>
            return %0 : tensor<f32>
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertEqual(program("helper"), program("other"))

  def test_a_nested_reference_s_parts_are_its_tables_names(self):
    # @inner::@helper names the nested module's @helper whatever the outer
    # module's private function is named.
    def program(name):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @{name}(%a: tensor<f32>) -> tensor<f32> {{
            %0 = stablehlo.add %a, %a : tensor<f32>
            return %0 : tensor<f32>
          }}
          func.func public @main(%x: tensor<f32>) -> tensor<f32>
              attributes {{test.uses = @inner::@helper}} {{
            %0 = func.call @{name}(%x) : (tensor<f32>) -> tensor<f32>
            return %0 : tensor<f32>
          }}
          module @inner {{
            func.func @helper(%a: tensor<f32>) -> tensor<f32> {{
              %0 = stablehlo.negate %a : tensor<f32>
              return %0 : tensor<f32>
            }}
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertEqual(program("helper"), program("other"))

  def test_a_private_function_s_own_name_is_not_its_canonical_one(self):
    # A function already named as a canonical name would be is named as any.
    def program(name):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(f"""
          func.func private @{name}(%a: tensor<f32>) -> tensor<f32> {{
            %0 = stablehlo.add %a, %a : tensor<f32>
            return %0 : tensor<f32>
          }}
          func.func public @main(%x: tensor<f32>) -> tensor<f32> {{
            %0 = func.call @{name}(%x) : (tensor<f32>) -> tensor<f32>
            return %0 : tensor<f32>
          }}""")
        return cache_key.ComputationDigests(module, False).shared

    self.assertEqual(program("helper"), program("private.0"))

  def test_private_functions_defined_in_another_order_key_alike(self):
    add = """
          func.func private @add(%a: tensor<f32>) -> tensor<f32> {
            %0 = stablehlo.add %a, %a : tensor<f32>
            return %0 : tensor<f32>
          }"""
    negate = """
          func.func private @negate(%a: tensor<f32>) -> tensor<f32> {
            %0 = stablehlo.negate %a : tensor<f32>
            return %0 : tensor<f32>
          }"""
    main = """
          func.func public @main(%x: tensor<f32>) -> tensor<f32> {
            %0 = func.call @add(%x) : (tensor<f32>) -> tensor<f32>
            %1 = func.call @negate(%0) : (tensor<f32>) -> tensor<f32>
            return %1 : tensor<f32>
          }"""

    def program(text):
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        return cache_key.ComputationDigests(module, False).shared

    self.assertEqual(program(add + negate + main), program(negate + main + add))

  def test_a_mosaic_gpu_kernel_written_at_two_places_keys_alike(self):
    # A real Pallas Mosaic GPU kernel, lowered for an H100 on any host, its
    # source lines moved: its module carries their locations, which the key
    # leaves out.
    try:
      from jax.experimental.pallas import mosaic_gpu as plgpu
    except ImportError:
      self.skipTest("this jaxlib has no Mosaic GPU")
    # A TMA copy and its barrier: operations whose properties only Mosaic
    # GPU's dialect reads.
    source = ("def kernel(x_ref, o_ref, smem, barrier):\n"
              "  plgpu.copy_gmem_to_smem(x_ref, smem, barrier)\n"
              "  plgpu.barrier_wait(barrier)\n"
              "  o_ref[...] = smem[...] + 1.0\n")

    def lowered(pad):
      namespace = {"plgpu": plgpu}
      exec(compile("\n" * pad + source, "kernels.py", "exec"), namespace)
      call = plgpu.kernel(
          namespace["kernel"],
          out_type=jax.ShapeDtypeStruct((128,), np.float32),
          scratch_types=[plgpu.SMEM((128,), np.float32), plgpu.Barrier()],
          num_threads=1, thread_name="wg")
      device = jax.sharding.AbstractDevice(
          device_kind="NVIDIA H100 80GB HBM3", platform="gpu", num_cores=132,
          compute_capability="9.0")
      mesh = jax.sharding.AbstractMesh((), (), abstract_device=device)
      with jax.sharding.use_abstract_mesh(mesh):
        return jax.jit(call).trace(
            jax.ShapeDtypeStruct((128,), np.float32)).lower(
                lowering_platforms=("cuda",)).compiler_ir("stablehlo")

    first, second = lowered(0), lowered(7)
    self.assertEqual(cache_key.ComputationDigests(first, False).keyed,
                     cache_key.ComputationDigests(second, False).keyed)

  def test_kernels_key_alike_from_threads_sharing_one_context(self):
    # Programs lowered back to back on a thread share one MLIR context
    # (`mlir.make_ir_context`), which another thread's lowerings may share too:
    # threads keying programs whose Mosaic GPU kernels need unregistered
    # dialects key each as one thread alone keys it, none failing to read its
    # kernel.
    with ir.Context() as kernel_ctx, ir.Location.unknown():
      kernel_ctx.allow_unregistered_dialects = True
      kernel = ir.Module.parse(
          "module {\n"
          '  "stable_mosaic_gpu.func"() ({\n'
          '    "stable_mosaic_gpu.return"() : () -> () '
          'loc("/home/ubuntu/s/trees/0/src/kernels.py":3:5)\n'
          "  }) : () -> ()\n"
          "}\n")
      out = io.BytesIO()
      kernel.operation.write_bytecode(out, desired_version=0)
      body = out.getvalue()

    with mlir.make_ir_context() as ctx, ir.Location.unknown():
      def program():
        module = ir.Module.parse(
            "module {\n"
            "  func.func public @main(%arg0: tensor<f32>) -> tensor<f32> {\n"
            "    %0 = stablehlo.custom_call @mosaic_gpu_v2(%arg0) "
            "{backend_config = \"\"} : (tensor<f32>) -> tensor<f32>\n"
            "    return %0 : tensor<f32>\n"
            "  }\n"
            "}\n")
        call = module.body.operations[0].regions[0].blocks[0].operations[0]
        call.attributes["mhlo.backend_config"] = ir.DictAttr.get(
            {"module": ir.StringAttr.get(body),
             "kernel_hash": ir.StringAttr.get(hashlib.sha256(body).digest())})
        return module

      alone = cache_key.ComputationDigests(program(), False).keyed
      self.assertFalse(ctx.allow_unregistered_dialects)
      programs = [program() for _ in range(1024)]

    def keyed(module):
      return cache_key.ComputationDigests(module, False).keyed

    # Threads switch as often as the interpreter lets them, so one's keying
    # runs between another's steps.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
      with concurrent.futures.ThreadPoolExecutor(16) as pool:
        keys = list(pool.map(keyed, programs))
    finally:
      sys.setswitchinterval(interval)
    self.assertEqual(keys, [alone] * len(programs))

  def test_triton_kernels_differing_in_a_property_key_apart(self):
    # Pallas Triton writes its kernels at the default bytecode version, which
    # keeps an operation's properties (a transpose's order) in a form only
    # Triton's dialect reads: the key reads them through it, so kernels that
    # differ only in one key apart, and one kernel from two checkouts alike.
    try:
      from jax._src.lib.triton import dialect as tt_dialect  # pytype: disable=import-error
    except ImportError:
      self.skipTest("this jaxlib has no Triton dialect")

    def program(order, path):
      with ir.Context() as kernel_ctx, ir.Location.unknown():
        tt_dialect.register_dialect(kernel_ctx)
        kernel = ir.Module.parse(
            "module {\n"
            "  tt.func @kernel(%arg0: tensor<4x4x4xf32>) -> tensor<4x4x4xf32> {\n"
            f"    %0 = tt.trans %arg0 {{order = array<i32: {order}>}} : "
            "tensor<4x4x4xf32> -> tensor<4x4x4xf32> "
            f'loc("{path}/src/kernels.py":3:5)\n'
            "    tt.return %0 : tensor<4x4x4xf32>\n"
            "  }\n"
            "}\n")
        out = io.BytesIO()
        kernel.operation.write_bytecode(out)
        body = out.getvalue()
      with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(
            "module {\n"
            "  func.func public @main(%arg0: tensor<f32>) -> tensor<f32> {\n"
            "    %0 = stablehlo.custom_call @__gpu$xla.gpu.triton(%arg0) "
            "{backend_config = \"\"} : (tensor<f32>) -> tensor<f32>\n"
            "    return %0 : tensor<f32>\n"
            "  }\n"
            "}\n")
        call = module.body.operations[0].regions[0].blocks[0].operations[0]
        call.attributes["mhlo.backend_config"] = ir.DictAttr.get(
            {"ir": ir.StringAttr.get(body)})
        return cache_key.ComputationDigests(module, False).keyed

    self.assertEqual(program("1, 0, 2", "/home/ubuntu/s/trees/caea5dc4fa46-1"),
                     program("1, 0, 2", "/home/ubuntu/s/trees/b7bd6a6dbee7-1"))
    self.assertNotEqual(program("1, 0, 2", "/home/ubuntu/s/trees/caea5dc4fa46-1"),
                        program("2, 1, 0", "/home/ubuntu/s/trees/caea5dc4fa46-1"))

  @jtu.thread_unsafe_test()  # env vars are not thread-safe
  def test_xla_flags(self):
    if jtu.is_device_tpu(version=4):
      raise unittest.SkipTest("TODO(b/240151176)")

    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()

    orig_xla_flags = os.getenv("XLA_FLAGS")
    orig_argv = sys.argv
    try:
      os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
      key1 = cache_key.get(computation, devices, compile_options, backend)
      os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=1"
      key2 = cache_key.get(computation, devices, compile_options, backend)
      self.assertNotEqual(key1, key2)

      os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
      key3 = cache_key.get(computation, devices, compile_options, backend)
      self.assertEqual(key1, key3)

      # Test flag in _xla_flags_to_exclude_from_cache_key
      os.environ["XLA_FLAGS"] = (
          "--xla_gpu_autotune_level=0 --xla_force_host_platform_device_count=8"
      )
      key4 = cache_key.get(computation, devices, compile_options, backend)
      self.assertEqual(key1, key4)

      # Test flags given on command line
      del os.environ["XLA_FLAGS"]
      sys.argv.append("--xla_gpu_autotune_level=0")
      key5 = cache_key.get(computation, devices, compile_options, backend)
      self.assertEqual(key1, key5)
      sys.argv.append("--xla_force_host_platform_device_count=8")
      self.assertEqual(key1, key5)

    finally:
      if orig_xla_flags is not None:
        os.environ["XLA_FLAGS"] = orig_xla_flags
      elif os.getenv("XLA_FLAGS") is not None:
        del os.environ["XLA_FLAGS"]
      sys.argv = orig_argv

  @jtu.thread_unsafe_test()  # env vars are not thread-safe
  def test_libtpu_init_args(self):
    if jtu.is_device_tpu(version=4):
      raise unittest.SkipTest("TODO(b/240151176)")

    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xla_client.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()

    orig_libtpu_init_args = os.getenv("LIBTPU_INIT_ARGS")
    orig_argv = sys.argv
    try:
      os.environ["LIBTPU_INIT_ARGS"] = (
          "--xla_spmd_threshold_for_windowed_einsum_mib=0"
      )
      key1 = cache_key.get(computation, devices, compile_options, backend)
      os.environ["LIBTPU_INIT_ARGS"] = (
          "--xla_spmd_threshold_for_windowed_einsum_mib=1"
      )
      key2 = cache_key.get(computation, devices, compile_options, backend)
      self.assertNotEqual(key1, key2)

    finally:
      if orig_libtpu_init_args is not None:
        os.environ["LIBTPU_INIT_ARGS"] = orig_libtpu_init_args
      elif os.getenv("LIBTPU_INIT_ARGS") is not None:
        del os.environ["LIBTPU_INIT_ARGS"]
      sys.argv = orig_argv

  def filled_compile_options(self):
    compile_options = xla_client.CompileOptions()
    compile_options.num_replicas = 1
    compile_options.num_partitions = 1
    shape = xla_client.Shape.array_shape(np.dtype(np.float32), [2])
    shape_array = [shape, shape]
    compile_options.argument_layouts = shape_array
    compile_options.executable_build_options.result_layout = shape

    device_assignment = xla_client.DeviceAssignment.create(
        np.arange(4).reshape(2, 2)
    )
    compile_options.device_assignment = device_assignment
    compile_options.executable_build_options.device_assignment = (
        device_assignment
    )
    compile_options.executable_build_options.fdo_profile = b"test_profile"
    return compile_options

  def get_hashed_value(
      self, hash_function, hash_function_input1, hash_function_input2=None):
    hash_obj = hashlib.sha256()
    if hash_function_input2 is not None:
      hash_function(hash_obj, hash_function_input1, hash_function_input2)
    else:
      hash_function(hash_obj, hash_function_input1)
    return hash_obj.digest().hex()


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
