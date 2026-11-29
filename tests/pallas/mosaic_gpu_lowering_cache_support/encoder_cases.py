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
"""The canonicalizer's cases: two values, and whether their encodings differ.

Each case is (name, a, b, expected), where expected is "equal" (one encoding),
"different" or "uncacheable" (the encoder raises `Uncacheable` for either). They
run in a process that has the sealed site's jax, as sealed classes (enums,
dataclasses, avals) are only encodable where the installation is sealed.
"""

import dataclasses
import enum
import functools
import importlib
import os
import pathlib
import struct

import jax
from jax import lax
import jax.numpy as jnp
import jax.tree_util as tree_util
import numpy as np

from jax._src import core as jax_core
from jax._src import literals
from jax._src import lowering_cache_test_classes as sealed_classes
from jax._src import lowering_cache_test_rules as sealed_rules
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax._src.pallas.mosaic_gpu import lowering_cache_encoding as cache_encoding
from jax._src.state import types as state_types
from jax.experimental.mosaic.gpu import tcgen05


@dataclasses.dataclass(frozen=True)
class Outside:
  value: int


class OutsideEnum(enum.Enum):
  A = 1


@tree_util.register_pytree_node_class
class OutsideNode:

  def __init__(self, x):
    self.x = x

  def tree_flatten(self):
    return (self.x,), None

  @classmethod
  def tree_unflatten(cls, aux, children):
    return cls(*children)


class Local:
  pass


def outside_function(f):
  def wrapper(*args, **kwargs):
    return f(*args, **kwargs)
  return wrapper


# A primitive that is named "add" as `lax.add_p` is, and that no sealed module holds.
_unsealed_add_p = jax_core.Primitive("add")


def _bits(b):
  return struct.unpack("<d", struct.pack("<Q", b))[0]


@dataclasses.dataclass(frozen=True)
class PjitFunction:
  """A class of a jitted function's name, wrapping a sealed function, whose own
  state differs: its name makes it no jitted function."""
  __wrapped__: object
  disabled: bool


class nb_func:  # pylint: disable=invalid-name
  """A class of nanobind's function's name and module."""
  __module__ = "nanobind"


def _primal(x):
  return x * x


def _other_primal(x):
  return x * x * x


def _calling(f, x):
  return f(x)


def _custom_jvp_jaxpr(primal, scale):
  """A jaxpr calling `primal` as a custom_jvp whose JVP scales the tangent by
  `scale`: kernels alike but in their derivative rules."""
  f = jax.custom_jvp(primal)
  f.defjvp(lambda primals, tangents: (f(*primals), scale * tangents[0]))
  return jax.make_jaxpr(functools.partial(_calling, f))(1.0).jaxpr


def cases():
  o1, o2, o3, o4 = object(), object(), object(), object()
  device = jax.devices()[0]
  f32 = np.dtype(np.float32)
  ref = lambda space: state_types.AbstractRef(
      jax_core.ShapedArray((8,), f32), space)
  layout = tcgen05.tmem_default_layout(packing=1)
  tmem = lambda collective: gpu_core.AbstractTMEMRef(
      jax_core.ShapedArray((128, 8), f32), gpu_core.TMEM, layout, collective)
  return [
      ("-0.0 and 0.0", 0.0, -0.0, "different"),
      ("equal floats", 1.5, 1.5, "equal"),
      ("NaN payloads", _bits(0x7ff8000000000000), _bits(0x7ff8000000000001), "different"),
      ("the same NaN", _bits(0x7ff8000000000001), _bits(0x7ff8000000000001), "equal"),
      ("True and 1", True, 1, "different"),
      ("1 and 1.0", 1, 1.0, "different"),
      ("int and np.int32", 1, np.int32(1), "different"),
      ("None and False", None, False, "different"),
      ("tuple and list", (1, 2), [1, 2], "different"),
      ("str and bytes", "a", b"a", "different"),
      ("dict order", {"a": 1, "b": 2}, {"b": 2, "a": 1}, "equal"),
      ("dict values", {"a": 1}, {"a": 2}, "different"),
      ("frozenset order", frozenset({1, 2, 3}), frozenset({3, 2, 1}), "equal"),
      ("bfloat16 and float16", np.dtype(jnp.bfloat16), np.dtype(np.float16), "different"),
      ("array dtype", np.array([1], np.int32), np.array([1.4e-45], np.float32), "different"),
      ("array values", np.array([1, 2]), np.array([1, 3]), "different"),
      # What a reader observes of an array beside its values: its strides (a
      # transposed copy's), and whether it can be written.
      ("array strides", np.arange(4.).reshape(2, 2).T.copy(),
       np.asfortranarray(np.arange(4.).reshape(2, 2).T), "different"),
      ("array writeability", np.arange(2.), np.arange(2.).view(), "equal"),
      ("array read-only", np.arange(2.), _read_only(np.arange(2.)), "different"),
      # A program's Python callable, which its lowering runs and which may emit
      # from anything it observes: never cached, whatever it holds.
      ("a program's callable", functools.partial(lax.add, 1),
       functools.partial(lax.add, 1), "uncacheable"),
      ("a dict in another order", {"a": 1, "b": 2}, {"b": 2, "a": 1}, "equal"),
      ("weak and strong type", jax_core.ShapedArray((), f32, weak_type=True),
       jax_core.ShapedArray((), f32, weak_type=False), "different"),
      ("weak aval alike", jax_core.ShapedArray((), f32, weak_type=True),
       jax_core.ShapedArray((), f32, weak_type=True), "equal"),
      ("typed and plain float", literals.TypedFloat(1.0, np.dtype(np.float32)), 1.0, "different"),
      ("ref memory space", ref(gpu_core.SMEM), ref(gpu_core.GMEM), "different"),
      ("tmem ref collective", tmem(False), tmem(True), "different"),
      ("tmem ref alike", tmem(True), tmem(True), "equal"),
      ("compare=False field", sealed_classes.WithIgnored(1, 2), sealed_classes.WithIgnored(1, 3), "different"),
      ("compare=False alike", sealed_classes.WithIgnored(1, 2), sealed_classes.WithIgnored(1, 2), "equal"),
      ("sealed enum", gpu_core.MemorySpace.SMEM, gpu_core.MemorySpace.GMEM, "different"),
      ("treedef structure", tree_util.tree_structure((1, 2)), tree_util.tree_structure([1, 2]), "different"),
      ("treedef alike", tree_util.tree_structure({"a": 1}), tree_util.tree_structure({"a": 2}), "equal"),
      ("frozen dataclass outside", Outside(1), Outside(1), "uncacheable"),
      ("enum outside", OutsideEnum.A, OutsideEnum.A, "uncacheable"),
      ("pytree node outside", tree_util.tree_structure(OutsideNode(1)),
       tree_util.tree_structure(OutsideNode(1)), "uncacheable"),
      ("function outside", outside_function, outside_function, "uncacheable"),
      ("mutable dataclass", sealed_classes.Mutable(1), sealed_classes.Mutable(1), "uncacheable"),
      ("set", {1}, {1}, "uncacheable"),
      # A bare object is an axis name warp_map makes: only which other
      # occurrences it equals is anything of it.
      ("one anonymous object twice", (o1, o1), (o1, o2), "different"),
      ("anonymous objects alike", (o1, o2), (o3, o4), "equal"),
      ("an instance of a class outside", Local(), Local(), "uncacheable"),
      ("an aval class with no encoder", jax_core.abstract_token, jax_core.abstract_token, "uncacheable"),
      ("the same primitive", lax.add_p, lax.add_p, "equal"),
      ("primitives of one name that two sealed modules hold", lax.add_p,
       sealed_rules.add_a_p, "different"),
      ("a primitive no sealed module holds", _unsealed_add_p, _unsealed_add_p, "uncacheable"),
      ("a class named as a jitted function", PjitFunction(lax.add, False),
       PjitFunction(lax.add, True), "uncacheable"),
      ("a class named as nanobind's function", nb_func(), nb_func(), "uncacheable"),
      ("a class of an installed package jax does not require",
       _installed_layout(), _installed_layout(), "uncacheable"),
      # A process's default device (a compile-ahead's target) is a device.
      ("the same device", device, device, "equal"),
      ("a device and none", device, None, "different"),
      # A custom derivative's call is keyed by the body it lowers, not by its
      # derivative rules, which are functions no lowering reads.
      ("custom_jvp calls differing in their rule",
       _custom_jvp_jaxpr(_primal, 2.0), _custom_jvp_jaxpr(_primal, 3.0), "equal"),
      ("custom_jvp calls differing in their body",
       _custom_jvp_jaxpr(_primal, 2.0), _custom_jvp_jaxpr(_other_primal, 2.0),
       "different"),
  ]


def _read_only(x):
  x.flags.writeable = False
  return x


def _installed_layout():
  import user_layouts  # pylint: disable=g-import-not-at-top
  return user_layouts.InstalledLayout()


def run():
  """What each case encodes to, against what it should: {name: outcome}, {name: expected}."""
  outcomes, expected = {}, {}
  for name, a, b, want in cases():
    expected[name] = want
    try:
      encoded_a = cache_encoding.Encoder().encode(a)
      encoded_b = cache_encoding.Encoder().encode(b)
      outcomes[name] = "equal" if encoded_a == encoded_b else "different"
    except cache_encoding.Uncacheable:
      outcomes[name] = "uncacheable"
  return {"outcomes": outcomes, "expected": expected}


def jaxpr_once():
  """A kernel's jaxpr met twice (`lowering_cache._jaxpr_encoded`): how often its
  equations were walked each time, and whether its encoding, a later part's
  encoding and the primitives read are alike either way."""
  import jax  # pylint: disable=g-import-not-at-top
  from jax._src.pallas.mosaic_gpu import lowering_cache  # pylint: disable=g-import-not-at-top

  jaxpr = jax.make_jaxpr(lambda x: jnp.sin(x) * 2 + 1)(
      jnp.ones((8,), jnp.float32)).jaxpr
  walked = []
  walk = cache_encoding.Encoder._jaxpr

  def counted(self, *args, **kwargs):
    walked.append(len(args))
    return walk(self, *args, **kwargs)

  cache_encoding.Encoder._jaxpr = counted
  try:
    # Encoded as a kernel that reads no mesh is (`_reads_jax_mesh`): no aval's placement.
    first_encoder, first = lowering_cache._jaxpr_encoded(jaxpr, False)
    met = len(walked)
    second_encoder, second = lowering_cache._jaxpr_encoded(jaxpr, False)
  finally:
    cache_encoding.Encoder._jaxpr = walk
  later = (jax.typeof(jnp.ones((8,), jnp.float32)),)
  return {
      "walked first": met, "walked again": len(walked) - met,
      "same encoding": first == second,
      "same later part": first_encoder.encode(later) == second_encoder.encode(later),
      "same primitives": first_encoder.primitives == second_encoder.primitives,
  }


def rules():
  """Which primitives a kernel may hold (`lowering_cache_registries.State.
  reached`): a call primitive, one a Mosaic GPU rule lowers, and one only a
  state discharge rule removes are reached; one with neither rule is refused."""
  from jax._src.lax import linalg  # pylint: disable=g-import-not-at-top
  from jax._src.pallas.mosaic_gpu import lowering_cache_registries as registries  # pylint: disable=g-import-not-at-top
  from jax._src.pallas.mosaic_gpu import lowering_cache_seal as sealing  # pylint: disable=g-import-not-at-top
  from jax._src.state import discharge  # pylint: disable=g-import-not-at-top

  state = registries.current()
  discharged = sorted(
      (p for p in discharge._discharge_rules.copy() if p not in state.lowered),
      key=lambda p: p.name)

  def outcome(primitive):
    try:
      state.reached([primitive])
    except sealing.Unsealed:
      return "refused"
    return "reached"

  return {
      "a Mosaic GPU rule": outcome(jax.lax.sin_p),
      "a discharge rule alone": sorted({outcome(p) for p in discharged}),
      "how many": len(discharged),
      "no rule": outcome(linalg.cholesky_p),
  }


def declared(package=None):
  """Whether each form of a callable an inline_mgpu body may take runs code of
  a declared package (`lowering_cache_encoding._declared`): what runs, not
  what it names. `package`, one this process declares, defines `body`, a
  `partial` subclass `Calling` overriding `__call__`, a callable class `Body`,
  and callable dataclasses `Frozen` (frozen) and `Thawed` (not)."""
  from jax._src.pallas.mosaic_gpu import lowering_cache_encoding as cache_encoding  # pylint: disable=g-import-not-at-top

  forms = {
      "a function": lax.add,
      "a partial": functools.partial(lax.add, 1),
      "a jitted function": jax.jit(lax.add),
      "a callable object": jnp.add,
      "a partial of a callable object": functools.partial(jnp.add, 1),
  }
  if package is not None:
    module = importlib.import_module(package)
    forms = {
        "a declared function": module.body,
        "a partial of a declared function": functools.partial(module.body, 1),
        "a partial subclass of a declared function": module.Calling(
            module.body, 1),
        "a declared callable object": module.Body(),
        "a declared frozen callable dataclass": module.Frozen(1),
        "a declared callable dataclass not frozen": module.Thawed(1),
        "a jitted declared function": jax.jit(module.body),
    }
  return {name: cache_encoding._declared(form) for name, form in forms.items()}


def sources(package, workdir):
  """What the seal answers (`Seal.source`) of declared and other files, and of
  which it resolved the path (``os.path.realpath``) or read a component
  (``os.lstat``): `package`'s ``part.py`` by its own path, through a linked
  directory and through a link to it, a file of no declared package, a file
  named as the declared one in another directory, a missing file, the link to
  it through more directory links than the system follows in one path, the
  linked path as a string of a class of its own, ``part.py`` replaced by a copy of
  its bytes and asked through another link, and a file asked of a seal
  declaring no package. Each path is spelled apart (the seal answers a path
  once)."""
  from jax._src.pallas.mosaic_gpu import lowering_cache_seal as sealing  # pylint: disable=g-import-not-at-top

  class _Path(str):
    pass

  work = pathlib.Path(workdir)
  real = os.path.realpath(os.path.join(
      os.path.dirname(importlib.import_module(package).__file__), "part.py"))
  for name in ("linked", "linked_later"):
    (work / name).symlink_to(os.path.dirname(real), target_is_directory=True)
  (work / "alias.py").symlink_to(real)
  (work / "loop").symlink_to(".", target_is_directory=True)
  (work / "plain.py").write_text("")
  (work / "sub").mkdir()
  (work / "sub" / "part.py").write_text("")
  seal = sealing.seal()
  bare = sealing.Seal(None, "declares no package", {}, 0.0, 0, 0)
  resolve, look = os.path.realpath, os.lstat
  calls = {"resolved": [], "read": []}

  def realpath(path, *args, **kwargs):
    calls["resolved"].append(path)
    return resolve(path, *args, **kwargs)

  def lstat(path, *args, **kwargs):
    calls["read"].append(path)
    return look(path, *args, **kwargs)

  paths, answers = {}, {}

  def ask(name, path, of=seal):
    paths[name] = path
    answer = of.source(path)
    answers[name] = None if answer is None else list(answer)

  os.path.realpath, os.lstat = realpath, lstat
  try:
    ask("declared", real)
    ask("declared through a linked directory", str(work / "linked" / "part.py"))
    ask("declared through a link to it", str(work / "alias.py"))
    ask("no declared package's", str(work / "plain.py"))
    ask("named as a declared file elsewhere", str(work / "sub" / "part.py"))
    ask("missing", str(work / "missing.py"))
    # More links than the system follows in one path, each resolving reads.
    ask("through more links than the system follows",
        str(work.joinpath(*["loop"] * 41, "alias.py")))
    ask("a string of a class of its own", _Path(f"{work}/linked/./part.py"))
    copy = pathlib.Path(real).with_name("part.py.copy")
    copy.write_bytes(pathlib.Path(real).read_bytes())
    os.replace(copy, real)
    ask("replaced, through another link", str(work / "linked_later" / "part.py"))
    ask("of a seal declaring no package", str(work / "bare.py"), of=bare)
  finally:
    os.path.realpath, os.lstat = resolve, look
  return {
      "answers": answers,
      "resolved": sorted(name for name, path in paths.items()
                         if any(seen is path for seen in calls["resolved"])),
      "read": sorted(name for name, path in paths.items()
                     if any(seen == path for seen in calls["read"])),
  }
