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

import json
import re

from absl.testing import absltest
import jax
from jax import lax
from jax._src import test_util as jtu
from jax.ad_checkpoint import checkpoint_name
from jax._src.lib.mlir import ir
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
  """A checkpoint name is its value's defining op's frontend attribute, which
  XLA keeps on the instruction defining the value's buffer."""

  def named_ops(self, f, *args):
    text = jax.jit(f).lower(*args).as_text()
    return [re.search(r'= "?(\w+\.\w+)', line).group(1)
            for line in text.splitlines() if 'checkpoint_name = "' in line]

  def test_a_name_tags_its_values_producer_through_a_reshape(self):
    named = self.named_ops(
        lambda x: checkpoint_name((x @ x).reshape(-1), "hidden"),
        jnp.ones((4, 4)))
    self.assertEqual(named, ["stablehlo.dot_general", "stablehlo.reshape"])

  def test_a_name_tags_its_values_producer_through_a_residual_anchor(self):
    # JAX anchors a saved residual with a reduce-precision to its own type,
    # which XLA may remove once fused: the value's producer carries the name.
    def loss(x):
      saved = jax.checkpoint(
          lambda x: jnp.sin(checkpoint_name(jnp.tanh(x), "hidden")),
          policy=jax.checkpoint_policies.save_only_these_names("hidden"))
      return saved(x).sum()
    self.assertEqual(self.named_ops(jax.grad(loss), jnp.ones(4)),
                     ["stablehlo.tanh", "stablehlo.reduce_precision"])

  def test_a_name_stops_at_a_reduce_precision_that_rounds(self):
    rounded = lambda x: lax.reduce_precision(x, exponent_bits=5,
                                             mantissa_bits=10)
    named = self.named_ops(
        lambda x: checkpoint_name(rounded(jnp.tanh(x)), "hidden"),
        jnp.ones(4, jnp.float32))
    self.assertEqual(named, ["stablehlo.reduce_precision"])

  def result_names(self, f, *args):
    """Each op of the lowered module naming its results apart
    (`RESULT_NAMES`), by its name, with that list."""
    module = jax.jit(f).lower(*args).compiler_ir("stablehlo")
    found = []

    def walk(operation):
      if "mhlo.frontend_attributes" in operation.attributes:
        attributes = ir.DictAttr(operation.attributes["mhlo.frontend_attributes"])
        if "checkpoint_result_names" in attributes:
          found.append((operation.name, json.loads(
              ir.StringAttr(attributes["checkpoint_result_names"]).value)))
      for region in operation.regions:
        for block in region.blocks:
          for inner in block.operations:
            walk(inner.operation)

    walk(module.operation)
    return found

  def test_a_name_on_one_result_of_a_variadic_op_names_that_result_alone(self):
    # sort's two results share one instruction: its own name would name the
    # unnamed sibling's buffer too, so the result is named by its index.
    def f(keys, values):
      _, sorted_values = lax.sort((keys, values), num_keys=1)
      return checkpoint_name(sorted_values, "values")
    args = jnp.arange(8.0), jnp.arange(8.0)
    self.assertEqual(self.named_ops(f, *args), [])
    self.assertEqual(self.result_names(f, *args),
                     [("stablehlo.sort", [[], ["values"]])])

  def test_a_result_name_holding_a_comma_is_one_name(self):
    def f(keys, values):
      _, sorted_values = lax.sort((keys, values), num_keys=1)
      return checkpoint_name(sorted_values, "q,k")
    self.assertEqual(self.result_names(f, jnp.arange(8.0), jnp.arange(8.0)),
                     [("stablehlo.sort", [[], ["q,k"]])])

  def test_a_name_on_one_of_two_calls_of_one_body_names_that_call_alone(self):
    # Two calls of one jaxpr share a lowered body; XLA inlines each into a
    # buffer of its own. A name on one call's result names its own copy of the
    # body, and the compiled program's buffers: one named, its sibling call's
    # and its sibling result's not.
    inner = jax.jit(lambda x: (jnp.tanh(x), jnp.sin(x)))
    def f(x, y):
      kept, dropped = inner(x)
      other, _ = inner(y)
      return checkpoint_name(kept, "kept") + dropped + other
    args = jnp.ones(4), jnp.full(4, 2.0)
    self.assertEqual(self.named_ops(f, *args), ["stablehlo.tanh"])
    hlo = jax.jit(f).lower(*args).compile().as_text()
    tanhs = [line for line in hlo.splitlines() if " tanh(" in line]
    self.assertLen(tanhs, 2)
    self.assertEqual(sum('checkpoint_name="kept"' in line for line in tanhs), 1)

  def functions(self, f, *args):
    """The functions ``f``'s lowered module holds, its own and its calls'."""
    module = jax.jit(f).lower(*args).compiler_ir("stablehlo")
    return [op for op in module.body.operations
            if op.operation.name == "func.func"]

  def test_a_name_on_a_forwarded_result_names_the_callers_producer(self):
    # A callee returning its argument as it is makes that result the caller's
    # value: the caller's tanh holds the buffer and is named, no body copied.
    inner = jax.jit(lambda z: (z, jnp.sin(z)))
    def f(x):
      kept, other = inner(jnp.tanh(x))
      return checkpoint_name(kept, "kept") + other
    plain = lambda x: sum(inner(jnp.tanh(x)))
    self.assertEqual(self.named_ops(f, jnp.ones(4)), ["stablehlo.tanh"])
    self.assertLen(self.functions(f, jnp.ones(4)),
                   len(self.functions(plain, jnp.ones(4))))

  def test_a_name_through_two_levels_of_calls_names_its_own_call_alone(self):
    # The middle call names a result of its leaf call, so the leaf is copied
    # for it; a name on one of two middle calls copies the middle, whose copy
    # calls that leaf copy too, so the leaf is copied again for it alone: the
    # sibling middle call's sine stays unnamed.
    leaf = jax.jit(lambda x: (jnp.tanh(x), jnp.sin(x)))
    def inner(x):
      first, second = leaf(x)
      return checkpoint_name(first, "inner"), second
    middle = jax.jit(inner)
    def f(x, y):
      kept, other = middle(x)
      _, rest = middle(y)
      return checkpoint_name(other, "outer") + kept + rest
    args = jnp.ones(4), jnp.full(4, 2.0)
    hlo = jax.jit(f).lower(*args).compile().as_text()
    sines = [line for line in hlo.splitlines() if " sine(" in line]
    self.assertLen(sines, 2)
    self.assertEqual(sum("outer" in line for line in sines), 1)

  def test_names_on_two_results_of_one_call_mark_one_copy_of_its_body(self):
    # The call's own copy is made once, every name on its results marking it;
    # its sibling call stays on the shared body.
    inner = jax.jit(lambda x: (jnp.tanh(x), jnp.sin(x)))
    def f(x, y):
      first, second = inner(x)
      other, _ = inner(y)
      return (checkpoint_name(first, "first")
              + checkpoint_name(second, "second") + other)
    plain = lambda x, y: sum(inner(x)) + inner(y)[0]
    args = jnp.ones(4), jnp.full(4, 2.0)
    self.assertEqual(sorted(self.named_ops(f, *args)),
                     ["stablehlo.sine", "stablehlo.tanh"])
    self.assertLen(self.functions(f, *args),
                   len(self.functions(plain, *args)) + 1)

  def test_a_name_on_a_call_launching_a_kernel_names_its_shared_body(self):
    # A callee launching a kernel (a custom call: LAPACK's Cholesky on a CPU)
    # is never copied for a call naming its result: the launch lowers once, as
    # in its unnamed twin's module, its shared body named, so every call's
    # buffer carries the name.
    inner = jax.jit(lambda x: jnp.linalg.cholesky(x @ x.T + 4 * jnp.eye(4)))
    def f(x, y):
      return checkpoint_name(inner(x), "factor") + inner(y)
    plain = lambda x, y: inner(x) + inner(y)
    args = jnp.ones((4, 4)), jnp.full((4, 4), 2.0)
    self.assertLen(self.functions(f, *args), len(self.functions(plain, *args)))
    text = str(jax.jit(f).lower(*args).compiler_ir("stablehlo"))
    launches = [line for line in text.splitlines()
                if "stablehlo.custom_call" in line]
    self.assertLen(launches, 1)
    self.assertNotEmpty(self.named_ops(f, *args))


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
