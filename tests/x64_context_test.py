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


import concurrent.futures
from functools import partial
import time
import warnings

from absl.testing import absltest
import numpy as np

import jax
from jax import custom_jvp, custom_vjp, grad, jvp
from jax import lax
from jax import random
import jax.numpy as jnp
from jax._src import config
from jax._src import reduction_order as ro
from jax._src import core
import jax._src.test_util as jtu


jax.config.parse_flags_with_absl()


class X64ContextTests(jtu.JaxTestCase):
  @jtu.sample_product(jit=jtu.JIT_IMPLEMENTATION)
  def test_make_array(self, jit):
    func = jit(lambda: jnp.array(np.float64(0)))
    dtype_start = func().dtype
    with jax.enable_x64():
      self.assertEqual(func().dtype, "float64")
    with jax.enable_x64(False):
      self.assertEqual(func().dtype, "float32")
    self.assertEqual(func().dtype, dtype_start)

  @jtu.sample_product(
    jit=jtu.JIT_IMPLEMENTATION,
    enable_or_disable=[True, False],
  )
  def test_correctly_capture_default(self, jit, enable_or_disable):
    # The fact we defined a jitted function with a block with a different value
    # of `jax.config.enable_x64` has no impact on the output.
    with jax.enable_x64(enable_or_disable):
      func = jit(lambda: jnp.array(np.float64(0)))
      func()

    expected_dtype = "float64" if jax.config._read("jax_enable_x64") else "float32"
    self.assertEqual(func().dtype, expected_dtype)

    with jax.enable_x64(True):
      self.assertEqual(func().dtype, "float64")
    with jax.enable_x64(False):
      self.assertEqual(func().dtype, "float32")

  @jtu.sample_product(jit=jtu.JIT_IMPLEMENTATION)
  @jtu.run_on_devices("cpu")  # Test presumes CPU precision
  def test_near_singular_inverse(self, jit):
    rng = jtu.rand_default(self.rng())

    @partial(jit, static_argnums=1)
    def near_singular_inverse(N=5, eps=1E-40):
      X = rng((N, N), dtype='float64')
      X = jnp.asarray(X)
      X = X.at[-1].mul(eps)
      return jnp.linalg.inv(X)

    with jax.enable_x64():
      result_64 = near_singular_inverse()
      self.assertTrue(jnp.all(jnp.isfinite(result_64)))

    with jax.enable_x64(False):
      result_32 = near_singular_inverse()
      self.assertTrue(jnp.any(~jnp.isfinite(result_32)))

  @jtu.sample_product(jit=jtu.JIT_IMPLEMENTATION)
  def test_while_loop(self, jit):
    @jit
    def count_to(N):
      return lax.while_loop(lambda x: x < N, lambda x: x + 1.0, 0.0)

    with jax.enable_x64():
      self.assertArraysEqual(count_to(10), jnp.float64(10), check_dtypes=True)

    with jax.enable_x64(False):
      self.assertArraysEqual(count_to(10), jnp.float32(10), check_dtypes=True)

  def test_thread_safety(self):
    def func_x32():
      with jax.enable_x64(False):
        time.sleep(0.1)
        return jnp.array(np.int64(0)).dtype

    def func_x64():
      with jax.enable_x64():
        time.sleep(0.1)
        return jnp.array(np.int64(0)).dtype

    with concurrent.futures.ThreadPoolExecutor() as executor:
      x32 = executor.submit(func_x32)
      x64 = executor.submit(func_x64)
      self.assertEqual(x64.result(), jnp.int64)
      self.assertEqual(x32.result(), jnp.int32)

  @jax.legacy_prng_key('allow')
  @jax.debug_key_reuse(False)
  @jtu.ignore_warning(category=UserWarning,
                      message="Explicitly requested dtype float64 is not available")
  def test_jit_cache(self):
    if jtu.test_device_matches(["tpu"]):
      self.skipTest("64-bit random not available on TPU")

    if config.explicit_x64_dtypes.value == config.ExplicitX64Mode.ERROR:
      self.skipTest("Test uses float64 which is not available")

    f = partial(random.uniform, random.PRNGKey(0), (1,), 'float64', -1, 1)
    with jax.enable_x64(False):
      for _ in range(2):
        f()
    with jax.enable_x64():
      for _ in range(2):
        f()

  def test_convert_element_type(self):
    # Regression test for part of https://github.com/jax-ml/jax/issues/5982
    with jax.enable_x64():
      x = jnp.int64(1)
    self.assertEqual(x.dtype, jnp.int64)

    y = x.astype(jnp.int32)
    self.assertEqual(y.dtype, jnp.int32)

    z = jax.jit(lambda x: x.astype(jnp.int32))(x)
    self.assertEqual(z.dtype, jnp.int32)

  def test_python_scalar(self):
    @jax.jit
    def f(a):
      with jax.enable_x64():
        return 2 + a
    self.assertEqual(f(1).dtype, jnp.int64)

  def test_grad(self):
    def fun(x):
      with jax.enable_x64(True):
        return jnp.sin(x)
    self.assertEqual(
        jax.grad(fun)(0.5).dtype,
        jnp.float64 if jax.config.x64_enabled else jnp.float32,
    )

  def test_sin(self):
    def fun(x):
      with jax.enable_x64(True):
        x = jnp.asarray(x, dtype=jnp.float64)
      return lax.sin(x)

    self.assertEqual(fun(0.5).dtype, jnp.float64)

  def test_mul(self):
    def fun(x, y):
      with jax.enable_x64(True):
        x = jnp.asarray(x, dtype=jnp.float64)
        y = jnp.asarray(y, dtype=jnp.float64)
      return lax.mul(x, y)

    self.assertEqual(fun(0.5, 1.5).dtype, jnp.float64)

  @jtu.sample_product(disable_jit=[True, False])
  def test_scan_with_contextmanager(self, disable_jit):
    with jax.disable_jit(disable_jit):
      def f(a):
        def body(carry, _):
          with jax.enable_x64():
            y = (carry + a).astype(jnp.int64)
            assert y.dtype == jnp.int64
            z = y.astype(jnp.int32)
          return carry, (z, y)
        return lax.scan(body, jnp.int32(2), jnp.arange(4))
      carry_out, ys_out = f(3)
      self.assertEqual(carry_out.dtype, jnp.int32)
      self.assertEqual(ys_out[0].dtype, jnp.int32)
      self.assertEqual(ys_out[1].dtype, jnp.int64)

  def test_custom_jvp(self):

    @custom_jvp
    def f(x):
      return x ** 2.

    @f.defjvp
    def f_jvp(xs, ts):
      x, = xs
      t, = ts
      self.assertTrue(jax.config.x64_enabled)
      return f(x), t * jnp.sin(x)

    def g(x):
      with jax.enable_x64():
        x = jnp.array(x, jnp.float64)
        return f(x)

    self.assertEqual(g(5.).dtype, jnp.float64)
    out_primal, out_tangent = jvp(g, (5.,), (1.,))
    self.assertEqual(out_primal.dtype, jnp.float64)
    self.assertEqual(out_tangent.dtype, jnp.float64)

    with jax.enable_x64(False):
      self.assertEqual(g(5.).dtype, jnp.float64)
      self.assertEqual(grad(g)(5.).dtype, jnp.float32)
      self.assertEqual(grad(grad(g))(5.).dtype, jnp.float32)
      self.assertEqual(grad(grad(grad(g)))(5.).dtype, jnp.float32)

    with jax.enable_x64(True):
      self.assertEqual(g(5.).dtype, jnp.float64)
      self.assertEqual(grad(g)(5.).dtype, jnp.float64)
      self.assertEqual(grad(grad(g))(5.).dtype, jnp.float64)
      self.assertEqual(grad(grad(grad(g)))(5.).dtype, jnp.float64)

  def test_custom_vjp(self):

    @custom_vjp
    def f(x):
      return x ** 2.

    def f_fwd(x):
      return f(x), jnp.sin(x)

    def f_bwd(res, t):
      return (res * t,)
    f.defvjp(f_fwd, f_bwd)

    def g(x):
      with jax.enable_x64():
        x = jnp.array(x, jnp.float64)
        return f(x)

    with jax.enable_x64(False):
      self.assertEqual(g(5.).dtype, jnp.float64)
      self.assertEqual(grad(g)(5.).dtype, jnp.float32)
      self.assertEqual(grad(grad(g))(5.).dtype, jnp.float32)
      self.assertEqual(grad(grad(grad(g)))(5.).dtype, jnp.float32)

    with jax.enable_x64(True):
      self.assertEqual(g(5.).dtype, jnp.float64)
      self.assertEqual(grad(g)(5.).dtype, jnp.float64)
      self.assertEqual(grad(grad(g))(5.).dtype, jnp.float64)
      self.assertEqual(grad(grad(grad(g)))(5.).dtype, jnp.float64)

  def test_explicit_x64_dtypes_allow(self):
    with config.explicit_x64_dtypes('allow'):
      with jax.enable_x64(False):
        val_np = np.array(1 << 40, dtype=np.int64)
        self.assertEqual(int(jnp.int64(val_np)), 1 << 40)
        self.assertEqual(int(jnp.int64(1 << 40)), 1 << 40)
        self.assertEqual(int(jnp.array(1 << 40, dtype=jnp.int64)), 1 << 40)

  def test_explicit_x64_dtypes_allow_reduce(self):
    with config.explicit_x64_dtypes('allow'):
      with jax.enable_x64(False):
        res = jnp.max(jnp.array([0, 1], dtype=jnp.int64))
        self.assertEqual(res, 1)
        self.assertEqual(res.dtype, jnp.int64)

  def test_explicit_x64_dtypes_allow_reduce_initial(self):
    with config.explicit_x64_dtypes('allow'):
      with jax.enable_x64(False):
        res = jnp.max(jnp.array([0, 1], dtype=jnp.int64), initial=0)
        self.assertEqual(res, 1)
        self.assertEqual(res.dtype, jnp.int64)

        res = jnp.max(jnp.array([0, 1], dtype=jnp.int64), initial=jnp.int64(5))
        self.assertEqual(res, 5)
        self.assertEqual(res.dtype, jnp.int64)

  def test_explicit_x64_dtypes_allow_shape_dtype_struct(self):
    # We canonicalize ShapeDtypeStruct dtypes at JAX boundary time so that explicit
    # 64-bit dtypes are respected when jax_explicit_x64_dtypes="allow".
    with config.explicit_x64_dtypes('allow'):
      with jax.enable_x64(False):
        def f(x):
          with jax.enable_x64():
            return x + jnp.int64(1)
        input_spec = jax.ShapeDtypeStruct((), np.int64)
        self.assertEqual(input_spec.dtype, np.dtype('int64'))
        lowered = jax.jit(f).lower(input_spec)
        compiled = lowered.compile()
        x = jnp.int64(42)
        res = compiled(x)
        self.assertEqual(res.dtype, jnp.int64)
        self.assertEqual(int(res), 43)

  def _check_explicit_x64_matches_x64(self, fn):
    with jax.enable_x64(True):
      expected = fn()
    with jax.enable_x64(False), config.explicit_x64_dtypes('allow'):
      actual = fn()
    jax.tree.map(
        lambda a, e: (
            self.assertEqual(a.dtype, e.dtype),
            self.assertArraysEqual(a, e),
        ),
        actual,
        expected,
    )

  def test_explicit_x64_dtypes_allow_log10(self):
    self._check_explicit_x64_matches_x64(
        lambda: (
            jnp.log10(jnp.array([0.1, 1.0, 10.0, 100.0], dtype=jnp.float64)),
            jnp.log10(jnp.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex128)),
        )
    )

  def test_explicit_x64_dtypes_allow_einsum(self):
    self._check_explicit_x64_matches_x64(
        lambda: jnp.einsum(
            'ij->i', jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float64)
        )
    )

  def test_explicit_x64_dtypes_allow_diag(self):
    self._check_explicit_x64_matches_x64(
        lambda: jax.jit(jnp.diag)(
            jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float64)
        )
    )

  def test_explicit_x64_dtypes_allow_nn_normal_initializer(self):
    init = jax.nn.initializers.normal(0.1)
    self._check_explicit_x64_matches_x64(
        lambda: init(random.key(0), (4,), jnp.float64)
    )

  def test_explicit_x64_dtypes_allow_cholesky_update(self):
    def fn():
      r = jnp.array([[2.0, 1.0], [0.0, 1.5]], dtype=jnp.float64)
      w = jnp.array([0.5, 0.25], dtype=jnp.float64)
      return lax.linalg.cholesky_update(r, w)
    self._check_explicit_x64_matches_x64(fn)

  def test_explicit_x64_dtypes_allow_reduce_window_jvp(self):
    def fn():
      x = jnp.array([1.0, 3.0, 2.0, 4.0], dtype=jnp.float64)
      t = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float64)
      def pool(a):
        return lax.reduce_window(
            a, jnp.array(-np.inf, dtype=jnp.float64), lax.max, (2,), (1,), 'VALID'
        )
      return jvp(pool, (x,), (t,))
    self._check_explicit_x64_matches_x64(fn)

  def test_explicit_x64_dtypes_allow_reduction_order_pad(self):
    pad_absent = ro.Pad(4, ro.ReductionOrder.linear, ro.PadVal.absent)
    pad_zero = ro.Pad(4, ro.ReductionOrder.linear, ro.PadVal.zero)
    def fn():
      x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
      y = jnp.array([4.0, 5.0, 6.0], dtype=jnp.float64)
      z = jnp.array([1.0 + 2.0j, 3.0 + 4.0j, 5.0 + 6.0j], dtype=jnp.complex128)
      return (
          jnp.sum(x, reduction_order=pad_absent),
          jnp.sum(x, reduction_order=pad_zero),
          jnp.sum(z, reduction_order=pad_absent),
          jnp.max(x, reduction_order=pad_absent),
          jnp.dot(x, y, reduction_order=pad_absent),
      )
    self._check_explicit_x64_matches_x64(fn)

  def test_explicit_x64_dtypes_allow_dawsn(self):
    self._check_explicit_x64_matches_x64(
        lambda: jax.scipy.special.dawsn(
            jnp.array([0.5, 4.0, 8.0], dtype=jnp.float64)
        )
    )

  def test_explicit_x64_dtypes_allow_zeta_jvp(self):
    def fn():
      x = jnp.array([2.5, 3.5], dtype=jnp.float64)
      q = jnp.array([1.5, 2.0], dtype=jnp.float64)
      tx = jnp.array([0.1, 0.2], dtype=jnp.float64)
      tq = jnp.array([0.3, 0.4], dtype=jnp.float64)
      return jvp(jax.scipy.special.zeta, (x, q), (tx, tq))
    self._check_explicit_x64_matches_x64(fn)

  def test_a_wide_trace_keeps_its_dtypes_under_later_transformations(self):
    # A float64 product traced in an x64 scope, staged (as a cond's branch, as
    # `lax.platform_dependent` stages one) and later batched, differentiated in
    # reverse mode and transposed outside that scope keeps float64: the rules
    # re-invoke dot_general and convert_element_type with the jaxpr's dtypes,
    # which canonicalization must not narrow, and no truncation warning fires.
    rng = np.random.RandomState(0)
    a = rng.standard_normal((3, 4, 5)).astype(np.float32)
    b = rng.standard_normal((5, 6)).astype(np.float32)

    def wide(x, y):
      with jax.enable_x64(True):
        product = jnp.einsum('ij,jk->ik', x.astype(jnp.float64), y.astype(jnp.float64),
                             precision=lax.Precision.HIGHEST)
        return product.astype(jnp.float32)

    def staged(x, y):
      return lax.cond(True, wide, lambda x, y: jnp.zeros((x.shape[0], y.shape[1]), jnp.float32), x, y)

    expected = np.einsum('bij,jk->bik', a.astype(np.float64), b.astype(np.float64)).astype(np.float32)
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      batched = jax.jit(jax.vmap(staged, in_axes=(0, None)))(a, b)
      gradient = jax.jit(jax.grad(lambda x, y: jnp.sum(jax.vmap(staged, in_axes=(0, None))(x, y)),
                                  argnums=1))(a, b)
    np.testing.assert_array_equal(batched, expected)
    self.assertEqual(batched.dtype, np.float32)
    expected_gradient = np.einsum('bij,bik->jk', a.astype(np.float64),
                                  np.ones((3, 4, 6))).astype(np.float32)
    np.testing.assert_array_equal(gradient, expected_gradient)

  def test_a_wide_max_and_pad_keep_their_dtypes_under_later_derivatives(self):
    # A float64 maximum, row maximum and pad traced in an x64 scope, staged (as
    # `lax.platform_dependent` stages one) and differentiated outside that scope, forward and in
    # reverse twice: max's and reduce_max's derivative weights and pad's transposed zero keep float64,
    # and no truncation warning fires.
    a = np.array([1., 2., 3.], np.float32)
    b = np.array([3., 2., 1.], np.float32)

    def wide(x, y):
      with jax.enable_x64(True):
        larger = jnp.maximum(x.astype(jnp.float64), y.astype(jnp.float64))
        larger = larger + jnp.max(larger) - jnp.max(larger)
        return lax.pad(larger, jnp.zeros((), jnp.float64), [(1, 1, 0)]).astype(jnp.float32)

    def staged(x):
      return lax.cond(True, wide, lambda x, y: jnp.zeros((x.shape[0] + 2,), jnp.float32), x, b)

    def squares(x):
      return jnp.sum(staged(x) ** 2)

    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      tangent = jax.jvp(staged, (a,), (np.ones(3, np.float32),))[1]
      gradient = jax.grad(squares)(a)
      second = jax.grad(lambda x: jnp.sum(jax.grad(squares)(x)))(a)
    # x wins the last entry, ties the middle one (half its weight) and loses the first.
    np.testing.assert_array_equal(tangent, [0., 0., 0.5, 1., 0.])
    np.testing.assert_array_equal(gradient, [0., 2., 6.])
    np.testing.assert_array_equal(second, [0., 0.5, 2.])

  def test_a_narrow_product_stated_wide_keeps_its_accumulation_when_batched(self):
    # A float32 product traced in an x64 scope with a float64 accumulator
    # (preferred_element_type), staged and batched outside that scope: the
    # batching rule binds the jaxpr's float64 as recorded, where canonicalizing
    # it again would accumulate in float32 and lose the 1 between the 1e8s.
    x = np.array([[1e8, 1., -1e8]], np.float32)
    y = np.ones((3, 1), np.float32)

    def wide(a, b):
      with jax.enable_x64(True):
        return lax.dot_general(a, b, (((1,), (0,)), ((), ())),
                               preferred_element_type=jnp.float64).astype(jnp.float32)

    def staged(a, b):
      return lax.cond(True, wide, lambda a, b: jnp.zeros((1, 1), jnp.float32), a, b)

    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      batched = jax.jit(jax.vmap(staged, in_axes=(0, None)))(x[None], y)
    np.testing.assert_array_equal(batched, [[[1.]]])

  def test_a_complex_abs_staged_wide_differentiates_outside_its_scope(self):
    # abs of a complex128 traced in an x64 scope, its JVP taken outside it:
    # the float64 magnitude goes back to complex128 as recorded, never to the
    # complex64 a request would canonicalize it to.
    def wide(z):
      with jax.enable_x64(True):
        return jnp.abs(z.astype(jnp.complex128)).astype(jnp.float32)

    def staged(z):
      return lax.cond(True, wide, lambda z: jnp.float32(0), z)

    # Staged once in the scope, differentiated outside it: the JVP of the
    # staged abs runs with x64 off.
    with jax.enable_x64(True):
      jaxpr = jax.make_jaxpr(staged)(jnp.complex64(3 + 4j))
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      grad = jax.grad(lambda z: core.jaxpr_as_fun(jaxpr)(z)[0])(
          jnp.complex64(3 + 4j))
    np.testing.assert_allclose(grad, np.complex64(0.6 - 0.8j), rtol=1e-6)

  def test_a_wide_power_staged_in_scope_differentiates_outside_it(self):
    # x ** y of float64 operands staged inside an x64 scope, differentiated
    # outside it: both partials stay float64, as recorded.
    def wide(x, y):
      return lax.pow(x, y)

    with jax.enable_x64(True):
      x, y = jnp.float64(2.0), jnp.float64(3.0)
      jaxpr = jax.make_jaxpr(wide)(x, y)
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      gx, gy = jax.grad(lambda x, y: core.jaxpr_as_fun(jaxpr)(x, y)[0],
                        argnums=(0, 1))(x, y)
    self.assertEqual((gx.dtype, gy.dtype), (np.float64, np.float64))
    np.testing.assert_allclose([gx, gy], [12.0, 8.0 * np.log(2.0)], rtol=1e-12)

  def test_a_wide_complex_convolution_computes_wide_outside_its_scope(self):
    # A complex128 convolution staged inside an x64 scope and run outside it
    # (on a GPU, through the real-convolution decomposition) computes in
    # complex128: its parts differ from 1 by 2**-40, which float32 rounds away.
    def wide(x, w):
      return lax.conv_general_dilated(
          x, w, (1,), 'VALID', preferred_element_type=jnp.complex128)

    eps = 2.0 ** -40
    xs = np.array([[[1 + eps + 1j, 1 - 1j, 2 + eps * 1j, 1j]]], np.complex128)
    ws = np.array([[[1 + 1j, 1 - eps]]], np.complex128)
    with jax.enable_x64(True):
      x, w = jnp.asarray(xs), jnp.asarray(ws)
      jaxpr = jax.make_jaxpr(wide)(x, w)
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      out = jax.jit(core.jaxpr_as_fun(jaxpr))(x, w)[0]
    expected = np.array([[[xs[0, 0, i] * ws[0, 0, 0] + xs[0, 0, i + 1] * ws[0, 0, 1]
                           for i in range(3)]]])
    self.assertEqual(out.dtype, np.complex128)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-15, atol=0)

  def test_a_wide_convolution_s_vjp_keeps_its_dtypes_outside_its_scope(self):
    # A float64 convolution of float32 operands traced in an x64 scope, its
    # VJP taken outside it: each cotangent comes back in its primal's dtype.
    x = np.ones((1, 1, 4), np.float32)
    w = np.ones((1, 1, 2), np.float32)

    def wide(x, w):
      with jax.enable_x64(True):
        return lax.conv_general_dilated(
            x, w, (1,), 'VALID',
            preferred_element_type=jnp.float64).astype(jnp.float32).sum()

    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      gx, gw = jax.grad(wide, argnums=(0, 1))(x, w)
    self.assertEqual((gx.dtype, gw.dtype), (np.float32, np.float32))
    np.testing.assert_array_equal(gx, [[[1., 2., 2., 1.]]])
    np.testing.assert_array_equal(gw, [[[3., 3.]]])

  def test_a_ragged_dot_user_request_canonicalizes_and_a_recorded_one_binds(self):
    # A user's float request to ragged_dot canonicalizes with x64 off, as dot's
    # does; a wide request staged in an x64 scope keeps its dtype when its
    # transformation rules run outside it.
    lhs = jnp.ones((4, 2), jnp.float32)
    rhs = jnp.ones((2, 2, 3), jnp.float32)
    sizes = jnp.array([2, 2], jnp.int32)
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('ignore', UserWarning)
      out = lax.ragged_dot(lhs, rhs, sizes, preferred_element_type=float)
    self.assertEqual(out.dtype, np.float32)

    def wide(l, r, s):
      with jax.enable_x64(True):
        return lax.ragged_dot(l, r, s,
                              preferred_element_type=jnp.float64).astype(
                                  jnp.float32).sum()

    def staged(l, r, s):
      return lax.cond(True, wide, lambda l, r, s: jnp.float32(0), l, r, s)

    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      gl, gr = jax.grad(staged, argnums=(0, 1))(lhs, rhs, sizes)
      # Its supported batching: every operand mapped on its leading axis.
      batched = jax.vmap(staged)(lhs[None], rhs[None], sizes[None])
    self.assertEqual((gl.dtype, gr.dtype), (np.float32, np.float32))
    np.testing.assert_array_equal(gl, np.full((4, 2), 3.0, np.float32))
    np.testing.assert_array_equal(batched, [24.0])

  def test_a_user_request_for_a_wide_dtype_on_a_wide_value_still_narrows(self):
    # A user's float64 request canonicalizes with x64 off whatever its operand
    # holds: only a transformation rule binds a jaxpr's dtype as recorded.
    with jax.enable_x64(True):
      wide = jnp.ones(3, jnp.float64)
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('ignore', UserWarning)
      self.assertEqual(lax.convert_element_type(wide, np.float64).dtype, np.float32)

  def test_a_user_request_for_a_wide_dtype_still_narrows(self):
    # A NumPy float64 operand is a user's value, not a wide trace's: with x64
    # off, converting it or asking a product for float64 still narrows.
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('ignore', UserWarning)
      converted = lax.convert_element_type(np.ones(3, np.float64), np.float64)
      product = lax.dot_general(np.ones((2, 2), np.float64), np.ones((2, 2), np.float64),
                                (((1,), (0,)), ((), ())), preferred_element_type=np.float64)
    self.assertEqual(converted.dtype, np.float32)
    self.assertEqual(product.dtype, np.float32)

  def test_a_default_dtype_request_on_a_wide_value_still_narrows(self):
    # Python's float, int and complex ask for the default dtype of their kind,
    # which with x64 off is the 32-bit one, whatever the operand holds: only a
    # dtype the trace itself states (a NumPy dtype, as a jaxpr's params hold
    # one) is kept for a wide operand.
    with jax.enable_x64(True):
      wide = {float: jnp.ones(3, jnp.float64), int: jnp.ones(3, jnp.int64),
              complex: jnp.ones(3, jnp.complex128)}
    expected = {float: np.float32, int: np.int32, complex: np.complex64}
    with jax.enable_x64(False), warnings.catch_warnings():
      warnings.simplefilter('ignore', UserWarning)
      for kind, operand in wide.items():
        self.assertEqual(lax.convert_element_type(operand, kind).dtype, expected[kind])
        self.assertEqual(operand.astype(kind).dtype, expected[kind])


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
