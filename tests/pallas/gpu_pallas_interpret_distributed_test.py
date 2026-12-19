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

import math
import os
import subprocess
import sys
import textwrap
import threading
from unittest import mock

from absl.testing import absltest
import jax
from jax import lax
from jax._src import test_util as jtu
from jax._src.pallas.mosaic_gpu.interpret import interpret_pallas_call as mosaic_interpret
from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams as InterpretParams
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp
import numpy as np


jax.config.parse_flags_with_absl()
jtu.request_cpu_devices(8)

P = jax.sharding.PartitionSpec


# TODO(nrink): Figure out how to safely run different instance of GPU
# interpret mode in parallel, and then remove this decorator.
@jtu.thread_unsafe_test_class()
class InterpretDistributedTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    mosaic_interpret.gpu_callbacks.reset_gpu_interpret_mode_state()

    if not jtu.test_device_matches(['cpu']):
      self.skipTest('CPU-only test')

    if jax.device_count() < 2:
      self.skipTest(f'requires at least 2 devices, found {jax.device_count()}')

  @jtu.parameterized.product(
      num_devices=list(range(2, 9)),
      shard_input=[False, True],
      shard_output=[False, True],
  )
  def test_pallas_call_under_shard_map(
      self, num_devices, shard_input, shard_output
  ):
    if not shard_input and not shard_output:
      self.skipTest('Skipping test configuration where nothing is sharded.')

    devices = jax.devices()[:num_devices]
    partition_spec = P('x')
    out_shape = (1,) if shard_output else (num_devices,)

    def kernel(x_ref, o_ref):
      dev_id = lax.axis_index('x')
      x_idx = 0 if shard_input else dev_id
      o_idx = 0 if shard_output else dev_id
      o_ref[o_idx] = x_ref[x_idx]

    x = np.arange(num_devices, dtype=jnp.int32)
    if shard_input:
      devices_mesh = jax.sharding.Mesh(devices, ['x'])
      sharding = jax.sharding.NamedSharding(devices_mesh, partition_spec)
      x = jax.device_put(x, sharding)

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=plgpu.GMEM)],
          out_specs=pl.BlockSpec(memory_space=plgpu.GMEM),
          out_shape=jax.ShapeDtypeStruct(out_shape, jnp.int32),
          interpret=InterpretParams(detect_races=True),
      )(x)

    devices = jax.devices()[:num_devices]
    mesh = jax.sharding.Mesh(devices, ['x'])
    y = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=partition_spec if shard_input else P(),
            out_specs=partition_spec if shard_output else P(),
            check_vma=False,
        )
    )(x)

    if not shard_output:
      y = np.array(
          [y.addressable_shards[i].data[i] for i in range(num_devices)]
      )

    np.testing.assert_array_equal(y, x)
    self.assertFalse(mosaic_interpret.get_races().races_found)

  @jtu.parameterized.product(
    num_devices=list(range(2, 5)),
    shard_input=[False, True],
    shard_output=[False, True],
  )
  def test_kernel_under_shard_map(self, num_devices, shard_input, shard_output):
    if not shard_input and not shard_output:
      self.skipTest('Skipping test configuration where nothing is sharded.')

    grid = (2, 3)
    grid_names = ('g0', 'g1')
    cluster = (2, 3)
    cluster_names = ('c0', 'c1')
    num_threads = 2
    thread_name = 't'
    num_total_threads = math.prod(grid) * math.prod(cluster) * num_threads

    devices = jax.devices()[:num_devices]
    partition_spec = P('x')
    out_shape = (
        (num_total_threads,)
        if shard_output
        else (num_devices * num_total_threads,)
    )

    def kernel(x_ref, o_ref):
      axes_dims = grid + cluster + (num_threads,)
      axes_names = grid_names + cluster_names + (thread_name,)

      flat_thread_id = jnp.int32(0)
      for i, name in enumerate(axes_names):
        stride = math.prod(axes_dims[i + 1 :])
        flat_thread_id += jax.lax.axis_index(name) * stride

      dev_id = lax.axis_index('x')
      x_idx = flat_thread_id
      if not shard_input:
        x_idx += dev_id * num_total_threads
      o_idx = flat_thread_id
      if not shard_output:
        o_idx += dev_id * num_total_threads
      o_ref[o_idx] = x_ref[x_idx]

    x = jnp.arange(num_devices * num_total_threads, dtype=jnp.int32)
    if shard_input:
      devices_mesh = jax.sharding.Mesh(devices, ['x'])
      sharding = jax.sharding.NamedSharding(devices_mesh, partition_spec)
      x = jax.device_put(x, sharding)

    def body(x):
      return plgpu.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct(out_shape, jnp.int32),
          grid=grid,
          grid_names=grid_names,
          cluster=cluster,
          cluster_names=cluster_names,
          num_threads=num_threads,
          thread_name=thread_name,
          interpret=InterpretParams(detect_races=True),
      )(x)

    devices = jax.devices()[:num_devices]
    mesh = jax.sharding.Mesh(devices, ['x'])
    y = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=partition_spec if shard_input else P(),
            out_specs=partition_spec if shard_output else P(),
            check_vma=False,
        )
    )(x)

    if not shard_output:
      y = np.concatenate([
          y.addressable_shards[i].data[
              i * num_total_threads : (i + 1) * num_total_threads
          ]
          for i in range(num_devices)
      ])

    np.testing.assert_array_equal(y, x)
    self.assertFalse(mosaic_interpret.get_races().races_found)


  @jtu.parameterized.parameters(2, 4)
  def test_kernel_with_barrier_under_shard_map(self, num_devices):
    # Each device copies its shard through a barrier of its own; one device's
    # kernel ends while another's still holds its barrier.
    def kernel(x_ref, o_ref, smem, barrier):
      plgpu.copy_gmem_to_smem(x_ref, smem, barrier)
      plgpu.barrier_wait(barrier)
      o_ref[...] = smem[...] + 1.0

    def body(x):
      return plgpu.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
          scratch_types=[
              plgpu.SMEM(x.shape, x.dtype),
              plgpu.Barrier(num_arrivals=1),
          ],
          interpret=InterpretParams(),
      )(x)

    mesh = jax.sharding.Mesh(jax.devices()[:num_devices], ['x'])
    x = jnp.arange(num_devices * 128 * 64, dtype=jnp.float32).reshape(-1, 64)
    x = jax.device_put(x, jax.sharding.NamedSharding(mesh, P('x')))
    f = jax.jit(
        jax.shard_map(body, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    )
    for _ in range(2):
      np.testing.assert_array_equal(f(x), x + 1.0)

  def test_nested_regs_scopes_while_another_device_finishes_a_cluster(self):
    # Device 0's first cluster finishes while device 1 is inside its first,
    # holding its outer REGS buffer (forced: the first `cluster_finished`,
    # device 0's as device 1 waits in its first cluster, waits for that
    # allocation, and device 1's inner scope for that finish). The inner scope's
    # buffer is a new one, and both scopes' deallocations find theirs: a reset
    # of every device's REGS IDs handed the outer's ID out again.
    from jax._src.pallas.mosaic_gpu.interpret import gpu_callbacks
    from jax._src.pallas.mosaic_gpu.interpret import shared_memory

    holds, finished = threading.Event(), threading.Event()
    allocate = shared_memory.GPUSharedMemory.get_next_wgmma_accumulator_id
    cluster_finished = gpu_callbacks.cluster_finished

    def allocated(memory, thread):
      regs_id = allocate(memory, thread)
      if thread.device_id == 1 and not holds.is_set():
        holds.set()
        if not finished.wait(60):
          raise TimeoutError("device 0's first cluster never finished")
      return regs_id

    # A failure in it (a wait timed out) fails the run, as the interpreter's
    # own callbacks do, rather than leave the other device at its barrier.
    @gpu_callbacks.fail_on_exception
    def finishing(*, token, **device):
      if finished.is_set():
        return cluster_finished(token=token, **device)
      if not holds.wait(60):
        raise TimeoutError("device 1 never allocated its outer REGS buffer")
      token = cluster_finished(token=token, **device)
      finished.set()
      return token

    def kernel(x_ref, o_ref):
      # Each grid point its own tile; each accumulator starts zeroed in the
      # interpreter.
      tile = pl.ds(lax.axis_index('g') * 64, 64)

      def outer(acc):
        def inner(again):
          o_ref[tile] = x_ref[tile] + acc[...] + again[...] + 1.0

        pl.run_scoped(inner, plgpu.ACC((64, 64), jnp.float32))

      pl.run_scoped(outer, plgpu.ACC((64, 64), jnp.float32))

    def body(x):
      return plgpu.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid=(2,),
          grid_names=('g',),
          interpret=InterpretParams(),
      )(x)

    mesh = jax.sharding.Mesh(jax.devices()[:2], ['x'])
    x = jnp.arange(2 * 2 * 64 * 64, dtype=jnp.float32).reshape(-1, 64)
    x = jax.device_put(x, jax.sharding.NamedSharding(mesh, P('x')))
    with (
        mock.patch.object(
            shared_memory.GPUSharedMemory, 'get_next_wgmma_accumulator_id',
            allocated),
        mock.patch.object(gpu_callbacks, 'cluster_finished', finishing),
    ):
      f = jax.jit(
          jax.shard_map(body, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
      )
      np.testing.assert_array_equal(f(x), x + 1.0)
    self.assertTrue(finished.is_set())

  def _run_bounded(self, script: str, *, devices: int = 1, timeout: int = 60):
    env = dict(os.environ)
    env['JAX_PLATFORMS'] = 'cpu'
    env['JAX_NUM_CPU_DEVICES'] = str(devices)
    env['PJRT_NPROC'] = '16'
    flags = env.get('XLA_FLAGS', '')
    flag = f'--xla_force_host_platform_device_count={devices}'
    env['XLA_FLAGS'] = f'{flags} {flag}'.strip()
    try:
      ran = subprocess.run(
          [sys.executable, '-c', textwrap.dedent(script)],
          env=env,
          capture_output=True,
          text=True,
          timeout=timeout,
      )
    except subprocess.TimeoutExpired:
      self.fail(f'Interpreted cluster test deadlocked past {timeout} s')
    self.assertEqual(ran.returncode, 0, ran.stderr[-2000:])
    self.assertIn('done', ran.stdout)

  def test_single_device_large_cluster_with_compute_and_barrier(self):
    # A single simulated GPU device with cluster=(8,), num_threads=3 runs 24
    # concurrent blocking warpgroups (>16-thread tf_XLAEigen) with compute
    # thunks and intra-cluster barriers. Isolated in a bounded child process
    # with PJRT_NPROC=16 so any deadlock fails cleanly instead of hanging.
    self._run_bounded("""
        import jax
        from jax import lax
        from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import mosaic_gpu as plgpu
        import jax.numpy as jnp
        import numpy as np

        num_blocks, num_threads = 8, 3

        def kernel(x_ref, w_ref, scratch_ref, o_ref, smem, bar, cluster_barrier):
          cid = lax.axis_index('c')
          tid = lax.axis_index('t')

          @pl.when(tid == 0)
          def _():
            plgpu.copy_gmem_to_smem(x_ref.at[cid, :, :], smem, bar)

          plgpu.barrier_wait(bar)
          a = smem[...]
          b = w_ref[...]
          p0 = a @ b
          p1 = (a + 1.0) @ b
          scratch_ref[cid, tid, :, :] = 0.5 * (p0 + p1)
          plgpu.barrier_arrive(cluster_barrier)
          plgpu.barrier_wait(cluster_barrier)
          o_ref[cid, tid, :, :] = scratch_ref[(cid + 1) % num_blocks, tid, :, :]

        x = jnp.arange(num_blocks * 64 * 64, dtype=jnp.float32).reshape(
            num_blocks, 64, 64
        )
        w = jnp.eye(64, dtype=jnp.float32) * 2.0
        out_type = jax.ShapeDtypeStruct(
            (num_blocks, num_threads, 64, 64), jnp.float32
        )
        f = jax.jit(
            plgpu.kernel(
                kernel,
                out_type=(out_type, out_type),
                scratch_types=dict(
                    smem=plgpu.SMEM((64, 64), jnp.float32),
                    bar=plgpu.Barrier(num_arrivals=1),
                    cluster_barrier=plgpu.ClusterBarrier(
                        collective_axes=('c',), num_arrivals=num_threads
                    ),
                ),
                cluster=(num_blocks,),
                cluster_names=('c',),
                num_threads=num_threads,
                thread_name='t',
                interpret=InterpretGPUParams(),
            )
        )
        _, got = f(x, w)
        expected = jnp.broadcast_to(
            jnp.roll(x * 2.0 + 1.0, -1, axis=0)[:, None, :, :],
            (num_blocks, num_threads, 64, 64),
        )
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
        print('done')
    """, devices=1)

  def test_cluster_barrier_under_shard_map_exceeding_execute_pool(self):
    # 4 devices x 2 cluster blocks x 3 warpgroups = 24 concurrent blocking
    # warpgroups (>16-thread tf_XLAEigen) with compute and cluster barriers,
    # isolated in a bounded child process with 4 CPU devices and PJRT_NPROC=16.
    self._run_bounded("""
        import jax
        from jax import lax
        from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams
        from jax.experimental.pallas import mosaic_gpu as plgpu
        import jax.numpy as jnp
        import numpy as np

        P = jax.sharding.PartitionSpec
        num_devices, num_blocks, num_threads = 4, 2, 3
        assert jax.device_count() == num_devices, jax.device_count()

        def kernel(x_ref, w_ref, scratch_ref, o_ref, cluster_barrier):
          cid = lax.axis_index('c')
          tid = lax.axis_index('t')
          prod = x_ref[0, cid, tid, :, :] @ w_ref[...]
          scratch_ref[0, cid, tid, :, :] = prod
          plgpu.barrier_arrive(cluster_barrier)
          plgpu.barrier_wait(cluster_barrier)
          o_ref[0, cid, tid, :, :] = scratch_ref[0, 1 - cid, tid, :, :]

        def body(x, w):
          out_type = jax.ShapeDtypeStruct(x.shape, x.dtype)
          _, out = plgpu.kernel(
              kernel,
              out_type=(out_type, out_type),
              scratch_types=dict(
                  cluster_barrier=plgpu.ClusterBarrier(
                      collective_axes=('c',), num_arrivals=num_threads
                  ),
              ),
              cluster=(num_blocks,),
              cluster_names=('c',),
              num_threads=num_threads,
              thread_name='t',
              interpret=InterpretGPUParams(),
          )(x, w)
          return out

        mesh = jax.sharding.Mesh(jax.devices()[:num_devices], ['x'])
        x = jnp.arange(
            num_devices * num_blocks * num_threads * 16 * 16, dtype=jnp.float32
        ).reshape(num_devices, num_blocks, num_threads, 16, 16)
        w = jnp.eye(16, dtype=jnp.float32) * 2.0
        x_sharded = jax.device_put(x, jax.sharding.NamedSharding(mesh, P('x')))
        f = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P('x'), P()),
                out_specs=P('x'),
                check_vma=False,
            )
        )
        got = f(x_sharded, w)
        expected = jnp.flip(x * 2.0, axis=1)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
        print('done')
    """, devices=4)

  def test_cluster_with_nested_warp_map_under_shard_map(self):
    self._run_bounded("""
        import jax
        from jax import lax
        from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams
        from jax.experimental.pallas import mosaic_gpu as plgpu
        import jax.numpy as jnp
        import numpy as np

        P = jax.sharding.PartitionSpec
        num_devices = 4
        assert jax.device_count() == num_devices, jax.device_count()

        def kernel(x_ref, scratch_ref, o_ref, cluster_barrier):
          cid = lax.axis_index('c')
          tid = lax.axis_index('t')

          @plgpu.warp_map
          def _per_warp(warp_id):
            scratch_ref[0, cid, tid, warp_id] = x_ref[0, cid, tid, warp_id] + 1.0

          plgpu.barrier_arrive(cluster_barrier)
          plgpu.barrier_wait(cluster_barrier)
          o_ref[0, cid, tid, :] = scratch_ref[0, 1 - cid, tid, :]

        def body(x):
          out_type = jax.ShapeDtypeStruct(x.shape, x.dtype)
          _, out = plgpu.kernel(
              kernel,
              out_type=(out_type, out_type),
              scratch_types=dict(
                  cluster_barrier=plgpu.ClusterBarrier(
                      collective_axes=('c',), num_arrivals=2
                  ),
              ),
              cluster=(2,),
              cluster_names=('c',),
              num_threads=2,
              thread_name='t',
              interpret=InterpretGPUParams(),
          )(x)
          return out

        mesh = jax.sharding.Mesh(jax.devices()[:num_devices], ['x'])
        x = jnp.arange(num_devices * 2 * 2 * 4, dtype=jnp.float32).reshape(
            num_devices, 2, 2, 4
        )
        x_sharded = jax.device_put(x, jax.sharding.NamedSharding(mesh, P('x')))
        f = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
            )
        )
        np.testing.assert_array_equal(f(x_sharded), jnp.flip(x + 1.0, axis=1))
        print('done')
    """, devices=4)

  def test_cluster_exception_under_shard_map_does_not_deadlock(self):
    self._run_bounded("""
        import re
        import jax
        from jax import lax
        from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams
        from jax.experimental.pallas import mosaic_gpu as plgpu
        import jax.numpy as jnp

        P = jax.sharding.PartitionSpec
        num_devices = 4
        assert jax.device_count() == num_devices, jax.device_count()

        def kernel(x_ref, o_ref):
          o_ref[0, lax.axis_index('c')] = x_ref[0, 0] + lax.axis_index('t')

        def body(x):
          return plgpu.kernel(
              kernel,
              out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
              cluster=(2,),
              cluster_names=('c',),
              num_threads=2,
              thread_name='t',
              interpret=InterpretGPUParams(detect_races=True),
          )(x)

        mesh = jax.sharding.Mesh(jax.devices()[:num_devices], ['x'])
        x = jnp.arange(num_devices * 4, dtype=jnp.int32).reshape(num_devices, 4)
        x_sharded = jax.device_put(x, jax.sharding.NamedSharding(mesh, P('x')))
        f = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
            )
        )
        try:
          f(x_sharded).block_until_ready()
        except jax.errors.JaxRuntimeError as exc:
          assert re.search('RACE DETECTED', str(exc)), str(exc)
        else:
          raise AssertionError('expected RACE DETECTED')
        print('done')
    """, devices=4)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
