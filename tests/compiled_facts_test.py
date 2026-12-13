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

"""The raw facts a compiled executable states for its readers: XLA's buffer
assignment and which call argument each entry parameter holds."""


import re

from absl.testing import absltest
import jax
from jax import lax
from jax._src import ad_checkpoint
from jax._src import test_util as jtu
from jax._src.lib import hlo
from jax._src.lib.mlir import ir
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp


class CompiledFactsTest(jtu.JaxTestCase):

  def test_each_entry_parameter_names_the_argument_it_holds(self):
    # x is unused and pruned, so the module's one parameter holds argument 1.
    pruned = jax.jit(lambda x, y: y * 2).lower(1.0, 2.0).compile()
    self.assertEqual(pruned.entry_arguments(), (1,))
    kept = jax.jit(lambda x, y: y * 2, keep_unused=True).lower(1.0, 2.0)
    self.assertEqual(kept.compile().entry_arguments(), (0, 1))

  def test_a_closed_over_constant_holds_no_argument(self):
    constant = jnp.arange(4.0)
    compiled = jax.jit(lambda x: x + constant).lower(jnp.ones(4)).compile()
    # The constant, where it is a parameter, holds no argument of the call.
    arguments = compiled.entry_arguments()
    self.assertEqual([a for a in arguments if a is not None], [0])

  def test_a_closed_over_tracer_holds_no_argument(self):
    # Compiled within another trace, closing over its value: that value is the
    # first parameter, the call's one argument the second.
    read = []
    x = jax.ShapeDtypeStruct((4,), jnp.float32)

    def outer(y):
      f = lambda x: x * y
      read.append(jax.jit(f).lower(x).compile().entry_arguments())
      return y

    jax.make_jaxpr(outer)(jnp.ones(4))
    self.assertEqual(read, [(None, 0)])

  @jtu.run_on_devices("cpu")
  def test_the_buffer_assignment_is_xlas_serialized(self):
    compiled = jax.jit(lambda x: x @ x.T).lower(jnp.ones((8, 4))).compile()
    assignment = compiled.buffer_assignment()
    self.assertIsInstance(assignment, bytes)
    self.assertNotEmpty(assignment)

  @jtu.run_on_devices("cuda")
  def test_a_gpu_executables_thunks_are_read_one_at_a_time(self):
    # Each thunk it runs, serialized apart with the kernel it launches, none a
    # sequence of thunks: the executable's kernels read without its serialized
    # form, which protobuf cannot hold past 2 GiB.
    compiled = jax.jit(lambda x: jnp.sin(x) * 2).lower(jnp.ones(1024)).compile()
    thunks = compiled.runtime_executable().carried_thunks()
    self.assertNotEmpty(thunks)
    for kernel, thunk in thunks:
      self.assertIsInstance(kernel, str)
      self.assertIsInstance(thunk, bytes)
      self.assertNotEmpty(thunk)
    self.assertTrue(any(kernel != "thunk" for kernel, _ in thunks))


class CheckpointNameTest(jtu.JaxTestCase):
  """A checkpoint name is a frontend attribute on the edge that makes its value
  (`ad_checkpoint.CHECKPOINT_NAME`), which XLA carries to the instruction it
  makes the value with."""

  def named(self, text, name, index=0):
    """The lines of ``text`` (a module, as text) naming result ``index``."""
    key = ad_checkpoint.checkpoint_key(index, name)
    return [line for line in text.splitlines() if key in line]

  def test_a_float_value_is_named_on_an_identity_anchor_of_its_own(self):
    text = jax.jit(lambda x: checkpoint_name((x @ x).reshape(-1), "hidden")
                   ).lower(jnp.ones((4, 4))).as_text()
    named, = self.named(text, "hidden")
    self.assertIn("stablehlo.reduce_precision", named)

  def test_a_name_holding_a_comma_or_a_slash_is_one_name(self):
    text = jax.jit(lambda x: checkpoint_name(jnp.tanh(x), "q,k/v")
                   ).lower(jnp.ones(4)).as_text()
    self.assertLen(self.named(text, "q,k/v"), 1)

  def test_a_name_reads_back_from_the_hlo_text_xla_writes(self):
    # XLA's HLO parser reads a frontend attribute's key only as its lexer's
    # identifier ([A-Za-z_][A-Za-z0-9_.-]*): a name of any characters reads
    # back, whole, from the text XLA's printer writes of the module.
    name = "q,k/v .2e é"
    text = jax.jit(lambda x: checkpoint_name(jnp.tanh(x), name)
                   ).lower(jnp.ones(4)).as_text(dialect="hlo")
    reread = hlo.hlo_module_from_text(text).to_string(
        hlo.HloPrintOptions.short_parsable())
    keys = re.findall(r"(checkpoint_name\.[A-Za-z0-9_.-]+)=", reread)
    self.assertEqual(ad_checkpoint.checkpoint_names(keys, 0), (name,))

  def test_an_integer_result_of_a_variadic_op_names_that_result_alone(self):
    def f(keys, values):
      _, sorted_values = lax.sort((keys, values), num_keys=1)
      return checkpoint_name(sorted_values, "values")
    module = jax.jit(f).lower(jnp.arange(8), jnp.arange(8)).compiler_ir()
    named = {}

    def visit(op):
      if "mhlo.frontend_attributes" in op.attributes:
        for attribute in ir.DictAttr(op.attributes["mhlo.frontend_attributes"]):
          named.setdefault(attribute.name, []).append(op.name)
      return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    self.assertEqual(named.get(ad_checkpoint.checkpoint_key(1, "values")),
                     ["stablehlo.sort"])
    self.assertNotIn(ad_checkpoint.checkpoint_key(0, "values"), named)

  def test_a_name_on_one_of_two_calls_of_one_body_names_that_call_alone(self):
    # Two calls of one jaxpr share a lowered body; XLA inlines each into a
    # buffer of its own. The name rides on the named call's edge in the
    # caller, so the compiled program names one call's value, not its
    # sibling's.
    inner = jax.jit(lambda x: (jnp.tanh(x), jnp.sin(x)))
    def f(x, y):
      kept, dropped = inner(x)
      other, _ = inner(y)
      return checkpoint_name(kept, "kept") + dropped + other
    lowered = jax.jit(f).lower(jnp.ones(4), jnp.full(4, 2.0))
    plain = jax.jit(lambda x, y: sum(inner(x)) + inner(y)[0]).lower(
        jnp.ones(4), jnp.full(4, 2.0))
    self.assertEqual(str(lowered.compiler_ir("stablehlo")).count("func.func"),
                     str(plain.compiler_ir("stablehlo")).count("func.func"))
    self.assertLen(self.named(lowered.compile().as_text(), "kept"), 1)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
