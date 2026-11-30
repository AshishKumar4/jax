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

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax._src import test_util as jtu
import numpy as np


def _rounded_mul_sum(a, b):
  product = a.astype(jnp.float32) * b.astype(jnp.float32)
  return product.astype(jnp.bfloat16).astype(jnp.float32).sum()


class CpuYnnStrictPrecisionTest(jtu.JaxTestCase):

  def test_a_fused_bf16_round_trip_is_rounded_without_excess_precision(self):
    # 1.25 * 1.0078125 = 1.259765625, whose bfloat16 is 1.2578125: 4096 of
    # them sum to 5152 exactly, unrounded to 5160. XLA:CPU fuses the program
    # with YNNPACK, whose convert rewrite widened the product's bf16 store back
    # to f32 (Dew row 14606).
    if jtu.device_under_test() != "cpu":
      self.skipTest("XLA:CPU's YNNPACK fusion")
    a = np.full((64, 64), 1.25, dtype=jnp.bfloat16)
    b = np.full((64, 64), 1.0078125, dtype=jnp.bfloat16)
    compiled = jax.jit(_rounded_mul_sum).lower(a, b).compile(
        compiler_options={"xla_allow_excess_precision": False})
    self.assertIn("__ynn_fusion", compiled.as_text())
    self.assertEqual(float(compiled(a, b)), 5152.0)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
