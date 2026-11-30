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

"""The canonical encoding of the values a lowering's key is made of.

The encoder is strict: anything it cannot encode exactly (a class outside the
sealed installation, a mutable container, an object it has no encoding for) raises
``Uncacheable``, and the lowering is made afresh. A primitive, a class and a
function are each known by the module that owns it (``lowering_cache_seal``), and
a primitive by the sealed module attribute that holds it, so that two primitives
of one name are two.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import re
import struct
import sys
import threading
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
from jax._src import core as jax_core
from jax._src import custom_derivatives
from jax._src import effects as jax_effects
from jax._src import flattree
from jax._src import frozen_dict
from jax._src import literals as jax_literals
from jax._src import mesh as mesh_lib
from jax._src import named_sharding
from jax._src import partition_spec
from jax._src import tree_util
from jax._src.lax import eval_jaxpr as eval_jaxpr_lib
from jax._src.lib import _jax
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax._src.pallas.mosaic_gpu import lowering_cache_seal as sealing
from jax._src.state import types as state_types
import numpy as np

_NB_FUNCTION = type(_jax.add_exclude_path)

# The params a primitive's every lowering reads, where that is fewer than it
# holds: a custom derivative's call lowers its body (`call_jaxpr`, MLIR's
# `_custom_jvp_vjp_call_lowering` and Mosaic GPU's `_eval_jaxpr_lowering_rule`),
# never its derivative rules, which are functions no encoding names.
_LOWERED_PARAMS: dict[jax_core.Primitive, tuple[str, ...]] = {
    custom_derivatives.custom_jvp_call_p: ("call_jaxpr",),
    custom_derivatives.custom_vjp_call_p: ("call_jaxpr",),
}
"""nanobind's function type, every function jaxlib's extension exports: a value is
one by its exact type, never by its class's name, which any class can take."""

_LEN = struct.Struct("<Q")
_MAX_DEPTH = 400


class _PrimitiveHolders:
  """Which sealed module attribute holds each primitive: its registration identity.

  A primitive is an object, and a name and a rule table do not say which: two
  primitives named "add" can both have sealed rules, which differ. The primitive
  a sealed installation has is the one a sealed module holds under a name
  (``jax._src.lax.lax.add_p``); one that no sealed module holds (a primitive a
  process made) has no identity a key could name, and its kernels are not cached.
  A primitive held under several names (re-exported) is identified by the first
  of the ``jax._src`` modules' by name, which every process that has the primitive
  has loaded. One a module of a declared source package holds is identified with
  that package's tree digest (``Seal.source_identity``).
  """

  def __init__(self):
    self._lock = threading.Lock()
    self._by_id: dict[int, tuple[str, str, jax_core.Primitive]] = {}
    self._module_count = -1

  def _scan(self) -> None:
    seal = sealing.seal()
    holders: dict[int, list[tuple[str, str, jax_core.Primitive]]] = {}
    for module_name, module in list(sys.modules.items()):
      if module is None:
        continue
      # A module's primitives first: one holding none adds no holder whatever
      # the seal says of its file, and the seal's reads of a file (its path
      # resolved, a stat) are most of a scan over every loaded module (row
      # 13752: ~4,100 a scan, each handing the GIL to a tracing thread).
      held = [(attribute, value) for attribute, value in list(vars(module).items())
              if isinstance(value, jax_core.Primitive)]
      if not held:
        continue
      file = getattr(module, "__file__", None)
      sealed = (module_name.partition(".")[0] in sealing.SEALED_MODULE_ROOTS
                and seal.holds(file))
      if not sealed and seal.source(file) is None:
        continue
      for attribute, value in held:
        holders.setdefault(id(value), []).append((module_name, attribute, value))
    self._by_id = {
        i: min(held, key=lambda h: (not h[0].startswith("jax._src"), h[0], h[1]))
        for i, held in holders.items()
    }
    self._module_count = len(sys.modules)

  def identity(self, primitive: jax_core.Primitive) -> tuple[str, str] | None:
    """The (module, attribute) of the sealed module that holds `primitive`.

    A primitive found where the last scan saw it held is answered without the
    lock: a scan replaces the map whole and never changes one it published, so
    a read sees one scan's. Only a miss takes the lock, to look again (row
    13752: tracing threads asking for primitives every scan had found waited
    on the lock while another thread held it, 9.85 s of a 4B start's lowering
    thread).
    """
    held = self._held(self._by_id, primitive)
    if held is not None:
      return held
    with self._lock:
      # The map another thread's scan published while this one waited.
      by_id = self._by_id
      held = self._held(by_id, primitive)
      # A primitive that is not found is looked for again only if modules were
      # loaded since the last look (one made by an import is held by its module)
      # or it is no longer held where it was (a module attribute rebound).
      if held is None and (
          len(sys.modules) != self._module_count or id(primitive) in by_id):
        self._scan()
        held = self._held(self._by_id, primitive)
      return held

  @staticmethod
  def _held(
      by_id: dict[int, tuple[str, str, jax_core.Primitive]],
      primitive: jax_core.Primitive,
  ) -> tuple[str, str] | None:
    """Where `by_id` (a scan's map) has `primitive` held, if that module
    attribute still holds it (an attribute can be rebound)."""
    held = by_id.get(id(primitive))
    if held is None:
      return None
    if getattr(sys.modules.get(held[0]), held[1], None) is not primitive:
      return None
    return held[0], held[1]


_HOLDERS = _PrimitiveHolders()


def _declared(fn: Any) -> bool:
  """Whether `fn` is a callable form whose call runs a function of a package
  the process declares (`lowering_cache_seal`'s sources), and runs nothing
  else: such a function, an exact `functools.partial` of such a form, a bound
  method of one, or a frozen dataclass's instance whose every class but
  `object` a declared package defines, its `__call__` a declared function and
  its fields its state (the key holds them all, `Encoder._dataclass`). Another
  subclass, callable object or wrapper may run code other than the function it
  names, which no key holds: none is admitted."""
  if type(fn) is functools.partial:
    return _declared(fn.func)
  if type(fn) is types.MethodType:
    return _declared(fn.__func__)
  cls = type(fn)
  if dataclasses.is_dataclass(fn) and cls.__dataclass_params__.frozen:
    return all(
        sealing.seal().source(
            getattr(sys.modules.get(c.__module__), "__file__", None)) is not None
        for c in cls.__mro__ if c is not object) and _declared(cls.__call__)
  return type(fn) is types.FunctionType and (
      sealing.seal().source(fn.__code__.co_filename) is not None)


def _admit(eqn: jax_core.JaxprEqn) -> None:
  """Refuses (Uncacheable) an inline_mgpu equation whose body no declared
  package defines.

  Its body is run by the lowering, and may emit from anything it observes
  (identity, iteration order, the hash seed): only a declared package's is,
  its declaration the promise that its emission follows from its inputs'
  values (`lowering_cache_seal.SOURCES_VARIABLE`). What runs is checked, not
  its wrapper (`_declared`).
  """
  from jax._src.pallas.mosaic_gpu import primitives as gpu_primitives  # pylint: disable=g-import-not-at-top

  if eqn.primitive is gpu_primitives.inline_mgpu_p and not _declared(
      eqn.params["mgpu_fn"]):
    raise Uncacheable(
        "a kernel holding an inline_mgpu body of no declared source package"
        " is not cached")


class Uncacheable(Exception):
  """This lowering cannot be keyed exactly: it is lowered afresh."""


def frame(tag: bytes, payload: bytes) -> bytes:
  return tag + _LEN.pack(len(payload)) + payload


def seq(tag: bytes, items: Sequence[bytes]) -> bytes:
  return tag + _LEN.pack(len(items)) + b"".join(items)


def string(s: str) -> bytes:
  return frame(b"S", s.encode("utf-8", "surrogatepass"))


def _python_class(cls: type) -> bool:
  """Whether `cls` and its bases are defined by Python files."""
  for base in cls.__mro__:
    if base is object:
      continue
    module = sys.modules.get(base.__module__)
    file = getattr(module, "__file__", None)
    if not file or not file.endswith(".py"):
      return False
  return True


def _stateless(x: Any) -> bool:
  """Whether `x` is an instance of a Python class and nothing more."""
  cls = type(x)
  if not _python_class(cls) or getattr(x, "__dict__", None):
    return False
  return all(
      getattr(base, "__slots__", ()) in ((), None, "") for base in cls.__mro__
      if base is not object
  )


class Encoder:
  """The canonical encoding of the values a lowering's key is made of.

  `Encoder.encode` raises `Uncacheable` for anything it cannot encode exactly:
  a value of a class outside the sealed installation, a mutable container, an
  object it has no encoding for. It records the primitives of the jaxprs it
  encodes.
  """

  def __init__(self, placed: bool = True,
               ignored: Mapping[jax_core.Primitive, tuple[str, ...]] | None = None,
               program: bool = True):
    # Whether it encodes a program (a kernel's jaxpr and its params): a Python
    # callable one holds (an inline_mgpu body) is run by its lowering, and may
    # emit from anything it can observe (what it holds, by identity or by
    # iteration order, the process's hash seed), which no key holds. Such a
    # kernel is cached only where a declared source package defines the
    # callable, which promises its emission follows from what the key holds.
    # A registry's rules are encoded as they are (`lowering_cache_registries`):
    # sealed code's own, as the key's identity.
    self.program = program
    # Whether an aval's placement (its sharding and its manual axes) is
    # encoded: not for a kernel that reads no mesh (`lowering_cache`'s
    # `_reads_jax_mesh`), whose avals are a shard's or the whole's alike.
    self.placed = placed
    # The params each primitive's equations key as None where not placed: its
    # placement alone, which its audited lowering never reads
    # (`lowering_cache`'s `_placement_ignored`).
    self.ignored = {} if ignored is None else dict(ignored)
    # Whether it met a function or a class of a declared source package (an
    # extension's code, however a sealed function holds it: its closure, a
    # partial's arguments), which a registry's snapshot reads
    # (`lowering_cache_registries.State.extended`).
    self.extended = False
    self.primitives: dict[jax_core.Primitive, bool] = {}
    self._callables: list[Any] = []
    # The bare `object()`s met (the axis name `warp_map` makes), by id, and the
    # objects, which keep each id from being another's.
    self._anonymous: dict[int, int] = {}
    self._anonymous_objects: list[object] = []
    self._class_identities: dict[type, bytes] = {}
    # The encodings of the interned avals and the dtypes met, by id, and the
    # objects, which keep each id from being another's: a jaxpr's equations
    # read the same few avals thousands of times (their encoding was over half
    # of a key's time), and an object's encoding is the same each time it is
    # met, its anonymous axis names numbered when it was first met.
    self._encoded: dict[int, bytes] = {}
    self._encoded_objects: list[object] = []

  # -- entry points

  def encode(self, x: Any) -> bytes:
    return self._e(x, 0)

  def copy(self) -> Encoder:
    """An encoder in this one's state: what it has met and numbered, so
    encoding on from either gives the same bytes."""
    other = object.__new__(Encoder)
    for name, value in vars(self).items():
      # Its tables copied; its settings, immutable, shared.
      setattr(other, name,
              value.copy() if isinstance(value, (dict, list)) else value)
    return other

  # -- the dispatch

  def _e(self, x: Any, depth: int) -> bytes:
    if depth > _MAX_DEPTH:
      raise Uncacheable("a value nests too deeply to encode")
    t = type(x)
    if x is None:
      return b"N"
    if t is bool:
      return b"B1" if x else b"B0"
    if t is int:
      return frame(b"I", str(x).encode())
    if t is float:
      return b"F" + struct.pack("<d", x)
    if t is complex:
      return b"C" + struct.pack("<dd", x.real, x.imag)
    if t is str:
      return string(x)
    if t is bytes:
      return frame(b"Y", x)
    if t is tuple:
      return seq(b"T", [self._e(i, depth + 1) for i in x])
    if t is list:
      return seq(b"L", [self._e(i, depth + 1) for i in x])
    if t is dict:
      return self._mapping(b"M", x.items(), depth)
    if t is frozenset:
      return seq(b"Z", sorted(self._e(i, depth + 1) for i in x))
    if t is slice:
      return seq(b"s", [self._e(i, depth + 1) for i in (x.start, x.stop, x.step)])
    if x is Ellipsis:
      return b"E"
    if t is collections.OrderedDict:
      return seq(b"O", [
          self._e(k, depth + 1) + self._e(v, depth + 1) for k, v in x.items()
      ])
    if isinstance(x, enum.Enum):
      return self._enum(x, depth)
    if isinstance(x, np.dtype):
      return self._once(x, self._np_dtype)
    if isinstance(x, (np.generic, np.ndarray)):
      return self._numpy_value(x)
    if t in jax_literals.typed_scalar_types:
      return seq(b"J", [
          self._class(t, "typed scalar class"), self._np_dtype(x.dtype),
          self._e({int: int, float: float, complex: complex}[
              t.__mro__[1]](x), depth + 1),
      ])
    if isinstance(x, type):
      return self._type(x)
    if isinstance(x, jax_core.Jaxpr):
      return self._jaxpr(x, depth)
    if isinstance(x, tree_util.PyTreeDef):
      return self._treedef(x, depth)
    if isinstance(x, jax_core.Tracer):
      # A tracer a jaxpr holds as a constant stands for a value of an enclosing
      # jaxpr (a Ref run_scoped is given), which a lowering is handed as an
      # operand: the aval is all it can read of it.
      return seq(b"tr", [self._aval(x.aval, depth + 1)])
    if isinstance(x, jax.Array):
      if self._callables:
        # Refused before it is read: a callable may read its shape alone, and
        # reading it to the host is a transfer the guard may refuse.
        raise Uncacheable("an array a callable holds is not read to key it")
      value = np.asarray(x)
      return seq(b"jx", [
          self._numpy_value(value), self._e(bool(jax_core.typeof(x).weak_type), depth + 1)
      ])
    aval_encoder = _AVAL_ENCODERS.get(t)
    if aval_encoder is not None:
      if t is jax_core.ShapedArray:  # interned: one object a value
        return self._once(x, lambda aval: aval_encoder(self, aval, depth))
      return aval_encoder(self, x, depth)
    if isinstance(x, jax_core.AbstractValue):
      raise Uncacheable(
          f"the aval class {t.__module__}.{t.__qualname__} has no encoder"
      )
    if isinstance(x, jax_core.Primitive):
      return seq(b"P", [
          string(x.name), self._e(bool(x.multiple_results), depth + 1),
          self._class(t, "primitive class"), self._holder(x),
      ])
    if t is named_sharding.NamedSharding:
      return self._sharding(x, depth)
    if t is partition_spec.P:
      return seq(b"p", [
          self._e(x._partitions, depth + 1), self._e(x.unreduced, depth + 1),
          self._e(x.reduced, depth + 1), self._e(x.unreduced_kind, depth + 1),
      ])
    if t is jax_core.ManualAxisType:
      return seq(b"vma", [
          self._e(x.varying, depth + 1), self._e(x.unreduced, depth + 1),
          self._e(x.reduced, depth + 1), self._e(x.unreduced_kind, depth + 1),
      ])
    if isinstance(x, (mesh_lib.Mesh, mesh_lib.AbstractMesh)):
      return self._mesh(x, depth)
    if isinstance(x, _jax.Device):
      # A device, as a mesh names its devices and by what a lowering could
      # read of it (a compile-only GPU's kind among them): a process's
      # `jax.default_device` is one, which a compile-ahead sets to its target.
      return seq(b"Dv", [
          string(x.platform), string(x.device_kind),
          self._e(int(x.id), depth + 1), self._e(int(x.process_index), depth + 1),
      ])
    if isinstance(x, jax_core.AxisEnv):
      return seq(b"ax", [
          self._e(tuple(x.axis_sizes.items()), depth + 1),
          self._e(frozenset(x.spmd_axis_names), depth + 1),
          self._e(frozenset(x.explicit_mesh_axis_names), depth + 1),
      ])
    if isinstance(x, frozen_dict.FrozenDict):
      return seq(b"X", [
          self._class(t, "mapping class"), self._mapping(b"M", x.items(), depth)
      ])
    if isinstance(x, flattree.FlatTree):
      return self._flat_tree(x, depth)
    if isinstance(x, types.ModuleType):
      if not sealing.seal().holds(getattr(x, "__file__", None)):
        raise Uncacheable(f"module {x.__name__} is not a sealed file")
      return frame(b"V", x.__name__.encode())
    if t is _NB_FUNCTION:
      return self._extension_function(x)
    if t is _jax.PjitFunction:
      wrapped = getattr(x, "__wrapped__", None)
      if not isinstance(wrapped, types.FunctionType):
        raise Uncacheable("a jitted function that wraps no Python function")
      return seq(b"Fj", [self._e(wrapped, depth + 1)])
    if isinstance(x, (types.FunctionType, functools.partial, types.MethodType,
                      types.BuiltinFunctionType)):
      return self._callable(x, depth)
    if dataclasses.is_dataclass(x):
      return self._dataclass(x, depth)
    if isinstance(x, tuple) and hasattr(x, "_fields"):
      return seq(b"Q", [self._class(t, "named tuple class")] + [
          self._e(i, depth + 1) for i in x
      ])
    if t is object:
      # An anonymous sentinel: what it is, is which of the other values it
      # equals, so it is named by the order it is first met.
      n = self._anonymous.get(id(x))
      if n is None:
        n = self._anonymous[id(x)] = len(self._anonymous)
        self._anonymous_objects.append(x)
      return frame(b"Ob", str(n).encode())
    if _stateless(x):
      # A sealed class's instance with no state (jax's UNSPECIFIED, AutoLayout
      # and other singletons): the class is all it is.
      return frame(b"W", self._class(t, "class"))
    raise Uncacheable(f"{t.__module__}.{t.__qualname__} has no encoding")

  # -- helpers

  def _once(self, x: Any, encode: Callable[[Any], bytes]) -> bytes:
    """`encode(x)`, once an immutable object `x`."""
    found = self._encoded.get(id(x))
    if found is None:
      found = self._encoded[id(x)] = encode(x)
      self._encoded_objects.append(x)
    return found

  def _class(self, cls: type, what: str) -> bytes:
    """A class a sealed module defines, by what it is (see `Seal.class_identity`)."""
    identity = self._class_identities.get(cls)
    if identity is None:
      try:
        identity = sealing.seal().class_identity(cls)
      except sealing.NotSealed as e:
        raise Uncacheable(
            f"{what} {cls.__module__}.{cls.__qualname__}: {e}"
        ) from e
      self._class_identities[cls] = identity
    module = sys.modules.get(cls.__module__)
    if sealing.seal().source(getattr(module, "__file__", None)) is not None:
      self.extended = True
    return frame(b"K", identity)

  def _mapping(self, tag: bytes, items, depth: int) -> bytes:
    encoded = [(self._e(k, depth + 1), self._e(v, depth + 1)) for k, v in items]
    # In order of its keys, but where a callable holds it (a partial's keywords,
    # an immutable mapping): one a lowering runs may iterate it, so its order is
    # part of what it reads.
    if not self._callables:
      encoded.sort(key=lambda kv: kv[0])
    return seq(tag, [k + v for k, v in encoded])

  def _enum(self, x: enum.Enum, depth: int) -> bytes:
    cls = type(x)
    # A member of a combined flag has no name: its value is what names it.
    member = string(x.name) if x.name is not None else self._e(x.value, depth + 1)
    return seq(b"U", [self._class(cls, "enum"), member])

  def _np_dtype(self, dt: np.dtype) -> bytes:
    if dt.subdtype is not None or dt.kind == "O":
      raise Uncacheable(f"the dtype {dt} has no encoding")
    if dt.fields is not None:
      # A structured dtype (jax's float0): its fields, in order.
      return seq(b"Ds", [
          string(str(dt.descr)), self._e(int(dt.itemsize), 1)
      ])
    return seq(b"D", [
        string(dt.name), string(dt.str), string(dt.kind), self._e(int(dt.itemsize), 1)
    ])

  def _numpy_value(self, x) -> bytes:
    if isinstance(x, np.ndarray):
      if x.dtype.kind == "O":
        raise Uncacheable("an object array has no encoding")
      cls = type(x)
      if cls is not np.ndarray and cls is not jax_literals.TypedNdArray:
        raise Uncacheable(f"the array class {cls.__qualname__} has no encoding")
      weak = bool(getattr(x, "aval", None) is not None and x.aval.weak_type) \
          if cls is jax_literals.TypedNdArray else False
      array = np.ascontiguousarray(x)
      # Its values, and what a reader observes of its layout beside them (a
      # callback a lowering runs may read either): its strides, as it is, and
      # whether it can be written.
      return seq(b"A", [
          frame(b"K", f"{cls.__module__}:{cls.__qualname__}".encode()),
          self._np_dtype(array.dtype),
          self._e(tuple(int(d) for d in array.shape), 1),
          frame(b"Y", array.tobytes()), self._e(weak, 1),
          self._e(tuple(int(d) for d in x.strides), 1),
          self._e(bool(x.flags.writeable), 1),
      ])
    if x.dtype.kind == "O":
      raise Uncacheable("an object scalar has no encoding")
    return seq(b"G", [self._np_dtype(x.dtype), frame(b"Y", x.tobytes())])

  def _type(self, x: type) -> bytes:
    if issubclass(x, np.generic):
      return seq(b"Kn", [self._np_dtype(np.dtype(x))])
    if x.__module__ == "builtins" and x in (
        bool, int, float, complex, str, bytes, type(None), tuple, list, dict,
        frozenset):
      return frame(b"Kb", x.__name__.encode())
    return self._class(x, "class")

  def _dataclass(self, x: Any, depth: int) -> bytes:
    cls = type(x)
    if isinstance(x, type):
      raise Uncacheable("a dataclass type has no instance encoding")
    if not cls.__dataclass_params__.frozen:
      raise Uncacheable(
          f"the dataclass {cls.__module__}.{cls.__qualname__} is not frozen"
      )
    # Every field, whether or not it takes part in the dataclass's comparison.
    return seq(b"Dc", [self._class(cls, "dataclass")] + [
        string(f.name) + self._e(getattr(x, f.name), depth + 1)
        for f in dataclasses.fields(x)
    ])

  def _flat_tree(self, x: flattree.FlatTree, depth: int) -> bytes:
    name = self._class(type(x), "flat tree class")
    if type(x) is flattree.FTTuple:
      return seq(b"Ft", [name, self._e(tuple(x.elts), depth + 1)])
    if type(x) is flattree.FTDict:
      return seq(b"Ft", [
          name, self._e(tuple(x.keys), depth + 1), self._e(tuple(x._vals), depth + 1)
      ])
    if type(x) is flattree.FTPyTree:
      return seq(b"Ft", [
          name, self._e(tuple(x.xs), depth + 1), self._e(x._tree, depth + 1)
      ])
    if type(x) is flattree.FTSingleton or type(x) is flattree.FTStatic:
      return seq(b"Ft", [name, self._e(x.val, depth + 1)])
    raise Uncacheable(
        f"the flat tree class {type(x).__qualname__} has no encoding"
    )

  def _treedef(self, treedef: tree_util.PyTreeDef, depth: int) -> bytes:
    if depth > _MAX_DEPTH:
      raise Uncacheable("a tree nests too deeply to encode")
    node = treedef.node_data()
    if node is None:
      return b"Tl"
    node_type, aux = node
    if node_type in (tuple, list, dict, type(None), collections.OrderedDict):
      type_enc = frame(b"Kb", node_type.__name__.encode())
    else:
      type_enc = self._class(node_type, "pytree node type")
    return seq(b"Tn", [
        type_enc, self._e(aux, depth + 1),
        seq(b"Tc", [self._treedef(c, depth + 1) for c in treedef.children()]),
    ])

  # -- callables

  def _extension_function(self, fn: Any) -> bytes:
    """A function of an extension module of the sealed installation, by name.

    Its code is in a file RECORD hashes; which function it is, is the name its
    module (a submodule of the extension, or the extension) has it under.
    """
    module_name = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if not isinstance(module_name, str) or not isinstance(qualname, str):
      raise Uncacheable("an extension function that does not say what it is")
    parts = module_name.split(".")
    for i in range(len(parts), 0, -1):
      root = sys.modules.get(".".join(parts[:i]))
      if root is not None and getattr(root, "__file__", None):
        break
    else:
      raise Uncacheable(f"the module {module_name} of {qualname} is not loaded")
    if not sealing.seal().holds(root.__file__):
      raise Uncacheable(
          f"{module_name}.{qualname} is of {root.__file__}, which the sealed"
          " installation does not hold")
    found = root
    for part in [*parts[i:], *qualname.split(".")]:
      found = getattr(found, part, None)
    if found is not fn:
      raise Uncacheable(
          f"{module_name}.{qualname} is not the object that module has by that name")
    return seq(b"Fx", [string(module_name), string(qualname)])

  def _callable(self, fn: Any, depth: int) -> bytes:
    """A callable the sealed installation defines, with what it closes over."""
    if self.program and type(fn) not in (
        types.FunctionType, functools.partial, types.MethodType):
      # A subclass or a builtin a program's lowering may run is no form whose
      # call is the function it names (`_declared`).
      raise Uncacheable(
          f"a kernel holding a {type(fn).__qualname__} its lowering runs is not"
          " cached")
    if any(fn is c for c in self._callables):
      return b"Fcycle"
    self._callables.append(fn)
    try:
      if isinstance(fn, functools.partial):
        return seq(b"Fp", [
            self._e(fn.func, depth + 1), self._e(tuple(fn.args), depth + 1),
            self._mapping(b"M", fn.keywords.items(), depth),
        ])
      if isinstance(fn, types.MethodType):
        return seq(b"Fm", [
            self._e(fn.__func__, depth + 1), self._e(fn.__self__, depth + 1)
        ])
      if isinstance(fn, types.BuiltinFunctionType):
        owner = fn.__self__
        if isinstance(owner, types.ModuleType) and (
            owner.__name__ in sys.stdlib_module_names
            or owner.__name__ == "builtins"
        ):
          return seq(b"Fb", [string(owner.__name__), string(fn.__qualname__)])
        raise Uncacheable(
            f"the builtin {fn.__qualname__} is not a standard library function"
        )
      try:
        identity = sealing.seal().function_identity(fn)
      except sealing.NotSealed as e:
        raise Uncacheable(str(e)) from e
      declared = sealing.seal().source(fn.__code__.co_filename) is not None
      if self.program and not declared:
        # A program's function is run by its lowering, as an inline_mgpu body
        # is (`_admit`): only a declared package's.
        raise Uncacheable(
            "a kernel holding a Python function of no declared source package"
            " is not cached")
      if declared:
        self.extended = True
      cells = []
      for cell in fn.__closure__ or ():
        try:
          contents = cell.cell_contents
        except ValueError:
          cells.append(b"Fempty")
          continue
        cells.append(self._e(contents, depth + 1))
      return seq(b"Ff", [
          identity,
          seq(b"Fc", cells),
          self._e(fn.__defaults__, depth + 1),
          self._e(fn.__kwdefaults__, depth + 1),
      ])
    finally:
      self._callables.pop()

  # -- jaxprs

  def _debug_info(self, info: Any, depth: int) -> bytes:
    if info is None:
      return b"N"
    source = info.func_src_info
    head, sep, tail = source.rpartition(" at ")
    if sep and re.fullmatch(r".*:\d+", tail):
      # "f at path:line": the path and line are a location, which no lowering
      # reads and no key holds.
      source = head
    return seq(b"Di", [
        string(info.func_name), self._e(info.arg_names, depth + 1), string(source),
    ])

  def _params(self, eqn: jax_core.JaxprEqn) -> list[tuple[str, Any]]:
    """An equation's params as a key reads them: a custom derivative's call
    by the body it lowers alone (`_LOWERED_PARAMS`); in a kernel that reads no
    mesh (not `placed`), each placement field its primitive's audited lowering
    ignores (`ignored`, by the primitive itself) as None, as an aval's
    placement is not encoded (`_shaped_array`): the kernel traced alone and by
    each shard of a manual mesh is one entry. Every other param, and every
    param of a kernel that reads its mesh, as it is."""
    lowered = _LOWERED_PARAMS.get(eqn.primitive)
    if lowered is not None:
      return [(name, eqn.params[name]) for name in lowered]
    ignored = () if self.placed else self.ignored.get(eqn.primitive, ())
    return [(name, None if name in ignored else value)
            for name, value in eqn.params.items()]

  def _jaxpr(self, jaxpr: jax_core.Jaxpr, depth: int) -> bytes:
    env: dict[jax_core.Var, int] = {}

    def bind(v: jax_core.Var) -> bytes:
      env[v] = len(env)
      drop = b"d" if isinstance(v, jax_core.DropVar) else b"v"
      return drop + _LEN.pack(env[v]) + self._aval(v.aval, depth + 1)

    def atom(a: Any) -> bytes:
      if isinstance(a, jax_core.Literal):
        return seq(b"l", [self._aval(a.aval, depth + 1), self._e(a.val, depth + 1)])
      if a in env:
        return b"r" + _LEN.pack(env[a])
      raise Uncacheable("a jaxpr reads a variable it does not bind")

    def effect(e: Any) -> bytes:
      cls = type(e)
      name = self._class(cls, "effect class")
      if isinstance(e, jax_effects.JaxprInputEffect):
        i = e.input
        if isinstance(i, jax_core.Var):
          # A variable of an enclosing jaxpr, or this one's.
          i_enc = b"r" + _LEN.pack(env[i]) if i in env else seq(
              b"ev", [self._aval(i.aval, depth + 1)])
        else:
          i_enc = self._e(i, depth + 1)
        return seq(b"Ef", [name, i_enc])
      if dataclasses.is_dataclass(e):
        return seq(b"Ef", [name, self._dataclass(e, depth + 1)])
      if _stateless(e):
        return seq(b"Ef", [name])
      if _python_class(cls) and not any(
          getattr(base, "__slots__", ()) not in ((), None, "")
          for base in cls.__mro__ if base is not object
      ):
        # An effect that holds its state in its attributes (a named axis's).
        return seq(b"Ef", [
            name, self._mapping(b"M", vars(e).items(), depth + 1)
        ])
      raise Uncacheable(f"the effect {cls.__qualname__} has no encoding")

    parts = [b"jaxpr", self._debug_info(jaxpr.debug_info, depth)]
    binders = [bind(v) for v in jaxpr.all_invars]
    parts.append(seq(b"in", binders))
    parts.append(self._e(len(jaxpr.consts), depth + 1))
    parts.append(seq(b"co", [self._e(c, depth + 1) for c in jaxpr.consts]))
    eqns = []
    for eqn in jaxpr.eqns:
      prim = self._primitive(eqn.primitive, depth)
      if self.program:
        _admit(eqn)
      invars = seq(b"ei", [atom(a) for a in eqn.invars])
      try:
        params = self._mapping(b"pa", self._params(eqn), depth)
      except Uncacheable as e:
        if " (in the params of " in str(e):
          raise
        raise Uncacheable(
            f"{e} (in the params of {eqn.primitive.name})"
        ) from e
      outvars = seq(b"eo", [bind(v) for v in eqn.outvars])
      effects = seq(b"ee", sorted(effect(e) for e in eqn.effects))
      fields = [prim, invars, params, outvars, effects]
      # The equation's XLA metadata, which its lowering reads (an operation
      # labeled `xla_no_contract` rounds on its own): only where it has some,
      # an equation without keeping the key it had.
      if eqn.ctx.xla_metadata:
        fields.append(self._mapping(
            b"xm", sorted(eqn.ctx.xla_metadata.items()), depth))
      eqns.append(seq(b"eq", fields))
    parts.append(seq(b"eqns", eqns))
    parts.append(seq(b"out", [atom(a) for a in jaxpr.outvars]))
    parts.append(seq(b"ef", sorted(effect(e) for e in jaxpr.effects)))
    parts.append(self._e(bool(jaxpr.is_high), depth + 1))
    return seq(b"J", parts)

  def _holder(self, prim: jax_core.Primitive) -> bytes:
    """The sealed module attribute that holds `prim`, or Uncacheable."""
    held = _HOLDERS.identity(prim)
    if held is None:
      raise Uncacheable(
          f"the primitive {prim.name} is held by no module of the sealed"
          " installation or of a declared source package")
    module = sys.modules.get(held[0])
    source = sealing.seal().source(getattr(module, "__file__", None))
    tree = [] if source is None else [sealing.seal().source_identity(source[0])]
    # A declared source package's primitive is an extension's, whatever rule it
    # reuses (a stock one reading the mesh by its params among them).
    self.extended |= source is not None
    return seq(b"Ph", [string(held[0]), string(held[1]), *tree])

  def _primitive(self, prim: jax_core.Primitive, depth: int) -> bytes:
    is_call = prim in eval_jaxpr_lib.call_primitives
    self.primitives[prim] = is_call
    return seq(b"Pr", [
        string(prim.name), self._e(bool(prim.multiple_results), depth + 1),
        self._e(is_call, depth + 1), self._class(type(prim), "primitive class"),
        self._holder(prim),
    ])

  # -- avals, shardings, meshes

  def _aval(self, aval: Any, depth: int) -> bytes:
    return self._e(aval, depth)

  def _shaped_array(self, aval: jax_core.ShapedArray, depth: int) -> bytes:
    return seq(b"Av", [
        self._e(tuple(aval.shape), depth + 1), self._e(aval.dtype, depth + 1),
        self._e(bool(aval.weak_type), depth + 1),
        self._e(aval.sharding if self.placed else None, depth + 1),
        self._e(aval.manual_axis_type if self.placed else None, depth + 1),
        self._e(aval.memory_space, depth + 1), self._e(aval.layout, depth + 1),
    ])

  def _abstract_ref(self, aval: state_types.AbstractRef, depth: int,
                    *extra: Any) -> bytes:
    return seq(b"Ar", [
        self._class(type(aval), "aval class"),
        self._e(aval.inner_aval, depth + 1),
        self._e(aval.memory_space, depth + 1), self._e(aval.kind, depth + 1),
        *(self._e(e, depth + 1) for e in extra),
    ])

  def _sharding(self, x: named_sharding.NamedSharding, depth: int) -> bytes:
    return seq(b"Sh", [
        self._e(x.mesh, depth + 1), self._e(x.spec, depth + 1),
        self._e(x._memory_kind, depth + 1),
        self._e(x._logical_device_ids, depth + 1),
    ])

  def _mesh(self, mesh: Any, depth: int) -> bytes:
    if isinstance(mesh, mesh_lib.AbstractMesh):
      return seq(b"Ma", [
          self._e(tuple(mesh.axis_sizes), depth + 1),
          self._e(tuple(mesh.axis_names), depth + 1),
          self._e(tuple(mesh.axis_types), depth + 1),
          self._e(mesh.abstract_device, depth + 1),
      ])
    if mesh.empty:
      return b"Me"
    return seq(b"Mc", [
        self._e(tuple(mesh.axis_names), depth + 1),
        self._e(tuple(int(s) for s in mesh.devices.shape), depth + 1),
        self._e(tuple(int(d.id) for d in mesh.devices.flat), depth + 1),
        self._e(tuple(mesh.axis_types), depth + 1),
    ])


def _encode_shaped_array(enc: Encoder, aval: Any, depth: int) -> bytes:
  return enc._shaped_array(aval, depth)


def _encode_abstract_ref(enc: Encoder, aval: Any, depth: int) -> bytes:
  return enc._abstract_ref(aval, depth)


def _encode_tmem_ref(enc: Encoder, aval: Any, depth: int) -> bytes:
  return enc._abstract_ref(aval, depth, aval.layout, aval.collective)


def _encode_ref_union(enc: Encoder, aval: Any, depth: int) -> bytes:
  return enc._abstract_ref(aval, depth, tuple(aval.refs))


# Each aval class a lowering can see, by exact class. Any other is uncacheable.
_AVAL_ENCODERS: dict[type, Callable[[Encoder, Any, int], bytes]] = {
    jax_core.ShapedArray: _encode_shaped_array,
    state_types.AbstractRef: _encode_abstract_ref,
    gpu_core.WGMMAAbstractAccumulatorRef: _encode_abstract_ref,
    gpu_core.AbstractTMEMRef: _encode_tmem_ref,
    pallas_core.AbstractRefUnion: _encode_ref_union,
}
