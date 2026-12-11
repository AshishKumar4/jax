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
"""Tests of the canonical encoding a Mosaic GPU lowering's key is made of.

The cases (`mosaic_gpu_lowering_cache_support.encoder_cases`) run in a process
that has the sealed site's jax, as sealed classes (enums, dataclasses, avals) are
only encodable where the installation is sealed.
"""

import os
import sys

from absl.testing import absltest

# The repository's pytest runs with --import-mode=importlib, which leaves this
# directory (and the support package in it) off sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mosaic_gpu_lowering_cache_support import harness  # pylint: disable=g-import-not-at-top,g-bad-import-order  # noqa: E402


class EncoderTest(harness.LoweringCacheTestCase):

  def test_the_canonicalizer_is_exact_and_strict(self):
    result = self.run_child(mode="encoder")["canonicalizer"]
    self.assertEqual(result["outcomes"].keys(), result["expected"].keys())
    for name, expected in result["expected"].items():
      with self.subTest(name):
        self.assertEqual(result["outcomes"][name], expected)


class JaxprEncodedOnceTest(harness.LoweringCacheTestCase):

  def test_a_jaxpr_met_before_is_read_and_keys_on_alike(self):
    # A kernel's jaxpr met again (a held trace a caller lowers in each program
    # calling it) takes its encoding without walking its equations, and the
    # key's later parts encode on from the same state either way.
    result = self.run_child(mode="jaxpr once")["jaxpr once"]
    self.assertGreater(result["walked first"], 0)
    self.assertEqual(result["walked again"], 0)
    self.assertTrue(result["same encoding"])
    self.assertTrue(result["same later part"])
    self.assertTrue(result["same primitives"])


class RulesTest(harness.LoweringCacheTestCase):

  def test_a_primitive_with_no_rule_is_refused_and_one_with_a_rule_reached(self):
    # A kernel's primitive is lowered by a Mosaic GPU rule or removed by a state
    # discharge rule; one with neither is not cached (`State.reached`).
    result = self.run_child(mode="rules")["rules"]
    self.assertEqual(result["a Mosaic GPU rule"], "reached")
    self.assertGreater(result["how many"], 0)
    self.assertEqual(result["a discharge rule alone"], ["reached"])
    self.assertEqual(result["no rule"], "refused")


class SourceTest(harness.LoweringCacheTestCase):

  def test_a_file_whose_path_cannot_resolve_to_a_declared_one_is_not_resolved(self):
    # The seal answers whether a file is a declared package's by its path and,
    # where that misses, by its resolved one. A path whose trailing components,
    # no links, end no declared path is answered without resolving it; a path
    # through a link (to a directory or to the file), a declared file replaced
    # by a copy of its bytes and asked through another link, a path with a
    # component the system cannot read (missing, or through more links than
    # it follows) and a path of another type are resolved; every answer is
    # what resolving gives. A seal
    # declaring no package answers a path without reading the file system.
    # POSIX paths alone: elsewhere every miss is resolved.
    if os.name != "posix":
      self.skipTest("POSIX paths")
    package = self.tmp / "declaredpkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "part.py").write_text("x = 1\n")
    path = os.pathsep.join(
        [str(self._site), str(harness.TESTS_PALLAS), str(self.tmp)])
    found = self.run_child(
        mode="sources", package="declaredpkg",
        env={"PYTHONPATH": path,
             "JAX_PALLAS_LOWERING_CACHE_SOURCES": "declaredpkg"})["sources"]
    answers = found["answers"]
    self.assertIsNotNone(answers["declared"])
    for name in ("declared through a linked directory",
                 "declared through a link to it",
                 "through more links than the system follows",
                 "a string of a class of its own",
                 "replaced, through another link"):
      self.assertEqual(answers[name], answers["declared"], name)
    for name in ("no declared package's", "named as a declared file elsewhere",
                 "missing", "of a seal declaring no package"):
      self.assertIsNone(answers[name], name)
    self.assertEqual(found["resolved"], [
        "a string of a class of its own", "declared through a link to it",
        "declared through a linked directory", "missing",
        "replaced, through another link",
        "through more links than the system follows"])
    self.assertNotIn("of a seal declaring no package", found["read"])


class DeclaredTest(harness.LoweringCacheTestCase):

  def test_what_an_inline_body_runs_is_checked_not_its_wrapper(self):
    # A function, and what a partial, a jitted function or a callable object
    # runs: none of a declared package here, so none is admitted.
    found = self.run_child(mode="declared")["declared"]
    self.assertEqual(found, dict.fromkeys(found, False))
    self.assertLen(found, 5)

  def test_only_a_declared_function_or_an_exact_partial_of_one_is_admitted(self):
    # A package the process declares: its function and an exact partial of it
    # run that function alone, and a frozen dataclass of its, its `__call__`, its
    # fields keyed whole; a partial subclass overriding `__call__`, a callable
    # object, a dataclass that is not frozen and a jitted function may run code
    # or hold state no key holds.
    package = self.tmp / "declaredpkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import functools\n"
        "def body(ctx, ref):\n  del ctx, ref\n"
        "class Calling(functools.partial):\n"
        "  def __call__(self, *args):\n    return None\n"
        "class Body:\n  def __call__(self, ctx, ref):\n    del ctx, ref\n"
        "import dataclasses\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class Frozen:\n  n: int\n"
        "  def __call__(self, ctx, ref):\n    del ctx, ref\n"
        "@dataclasses.dataclass\n"
        "class Thawed:\n  n: int\n"
        "  def __call__(self, ctx, ref):\n    del ctx, ref\n")
    path = os.pathsep.join(
        [str(self._site), str(harness.TESTS_PALLAS), str(self.tmp)])
    found = self.run_child(
        mode="declared", package="declaredpkg",
        env={"PYTHONPATH": path,
             "JAX_PALLAS_LOWERING_CACHE_SOURCES": "declaredpkg"})["declared"]
    self.assertEqual(found, {
        "a declared function": True,
        "a partial of a declared function": True,
        "a partial subclass of a declared function": False,
        "a declared callable object": False,
        "a declared frozen callable dataclass": True,
        "a declared callable dataclass not frozen": False,
        "a jitted declared function": False,
    })


class PrimitiveHoldersTest(harness.LoweringCacheTestCase):

  def test_the_seal_is_asked_of_modules_holding_a_primitive_alone(self):
    # A module holding no primitive adds no holder whatever the seal says of
    # its file, so the scan asks the seal of none (row 13752: each of ~4,100
    # files a scan read resolved or stat'ed); one holding a primitive under a
    # declared source is its holder.
    import types  # pylint: disable=g-import-not-at-top
    from unittest import mock  # pylint: disable=g-import-not-at-top

    from jax._src import core as jax_core  # pylint: disable=g-import-not-at-top
    from jax._src.pallas.mosaic_gpu import lowering_cache_encoding as cache_encoding  # pylint: disable=g-import-not-at-top
    from jax._src.pallas.mosaic_gpu import lowering_cache_seal as sealing  # pylint: disable=g-import-not-at-top

    asked = []

    class Seal:

      def holds(self, file):
        asked.append(file)
        return False

      def source(self, file):
        asked.append(file)
        return "a declared package" if file == "/declared/held.py" else None

    empty = types.ModuleType("dew_test_holds_none")
    empty.__file__ = "/declared/empty.py"
    empty.value = 1
    held = types.ModuleType("dew_test_holds_one")
    held.__file__ = "/declared/held.py"
    held.made_p = jax_core.Primitive("dew_test_made")
    with mock.patch.dict(sys.modules, {empty.__name__: empty, held.__name__: held}), \
        mock.patch.object(sealing, "seal", lambda: Seal()):
      holders = cache_encoding._PrimitiveHolders()  # pylint: disable=protected-access
      self.assertEqual(holders.identity(held.made_p), (held.__name__, "made_p"))
    self.assertNotIn(empty.__file__, asked)
    self.assertIn(held.__file__, asked)

  def test_a_primitive_found_is_answered_while_another_thread_holds_the_lock(self):
    # A primitive a scan found is answered without the holders' lock, which a
    # thread scanning for a primitive not found holds (row 13752: 9.85 s of a 4B
    # start's lowering thread waited there); one not found waits for the lock
    # and is looked for again.
    import threading  # pylint: disable=g-import-not-at-top
    import types  # pylint: disable=g-import-not-at-top
    from unittest import mock  # pylint: disable=g-import-not-at-top

    from jax._src import core as jax_core  # pylint: disable=g-import-not-at-top
    from jax._src.pallas.mosaic_gpu import lowering_cache_encoding as cache_encoding  # pylint: disable=g-import-not-at-top
    from jax._src.pallas.mosaic_gpu import lowering_cache_seal as sealing  # pylint: disable=g-import-not-at-top

    class Seal:

      def holds(self, file):
        return False

      def source(self, file):
        return "a declared package" if file == "/declared/held.py" else None

    held = types.ModuleType("dew_test_holds_one")
    held.__file__ = "/declared/held.py"
    held.made_p = jax_core.Primitive("dew_test_made")
    held.later_p = None
    with mock.patch.dict(sys.modules, {held.__name__: held}), \
        mock.patch.object(sealing, "seal", lambda: Seal()):
      holders = cache_encoding._PrimitiveHolders()  # pylint: disable=protected-access
      self.assertEqual(holders.identity(held.made_p), (held.__name__, "made_p"))
      later = jax_core.Primitive("dew_test_later")
      answers = {}

      def ask(name, primitive):
        answers[name] = holders.identity(primitive)

      with holders._lock:  # pylint: disable=protected-access
        found = threading.Thread(target=ask, args=("found", held.made_p))
        found.start()
        found.join(timeout=10)
        self.assertFalse(found.is_alive())
        self.assertEqual(answers, {"found": (held.__name__, "made_p")})
        held.later_p = later
        missed = threading.Thread(target=ask, args=("missed", later))
        missed.start()
        missed.join(timeout=0.5)
        self.assertTrue(missed.is_alive())
        # A module loaded since the last scan: the miss scans again.
        sys.modules["dew_test_loaded_since"] = types.ModuleType("dew_test_loaded_since")
      missed.join(timeout=60)
      self.assertEqual(answers["missed"], (held.__name__, "later_p"))


if __name__ == "__main__":
  absltest.main()
