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

"""The sealed installation: the code a Mosaic GPU lowering runs is the installed one.

Each process hashes every file the ``RECORD`` manifests of the installed ``jax``,
``jaxlib`` and CUDA plugin distributions list, and compares it with the manifest
(the installed bytes, not their size and modification time). A file that differs,
a manifest that is missing (an editable or source install) or a file that cannot
be read leaves the process unsealed; the digest of a sealed one is the hash of
the manifests. ``Seal.verify_loaded`` holds a jax or jaxlib module loaded after
that to the same RECORD.

What a key names is then known by where it is defined, which the sealed code
fixes: ``Seal.class_identity`` and ``Seal.function_identity`` name a class or a
function by the module that owns it (a file of the installation, of the
standard library or of an installed package, whose version is part of every key),
and ``Seal.code_identity`` a code object of the installation by its file, its
line, its name and a hash of what it does (two lambdas of one file and one name
are two). A class or function that no such module owns has no identity, which
makes what holds it uncacheable.

A process may declare packages of its own sealed by their source
(``JAX_PALLAS_LOWERING_CACHE_SOURCES``, their top-level names separated by
commas): each declared package's every Python file is hashed once, and its
code, classes and primitives are named as the installation's are, with the
digest of the package's whole tree in their identity. An entry that holds such
code is then read by a process of the same tree alone; one that holds none is
unaffected. The declaration is the process's statement that the package's code
a lowering runs (an ``inline_mgpu`` body) reads nothing but its arguments, its
closure and the package's code, and emits from their values alone: not from an
object's identity, an unordered collection's iteration order or the process's
hash seed. A kernel holding any other Python callable its lowering runs (JAX's
own included) is not cached.
"""

from __future__ import annotations

import base64
import concurrent.futures
import csv
import enum
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import posixpath
import re
import stat
import struct
import sys
import sysconfig
import threading
import time
import types
from collections.abc import Sequence
from typing import Any

# The distributions whose installed files are the code that lowers.
_SEALED_DISTRIBUTIONS = re.compile(r"^(jax|jaxlib|jax-cuda\d+-.+)$")
_REQUIRED_DISTRIBUTIONS = ("jax", "jaxlib")
# Whose modules must all be files of those distributions.
SEALED_MODULE_ROOTS = frozenset({"jax", "jaxlib"})

# Private: where the distributions' manifests are looked for. None is the
# interpreter's sys.path. A test sets it to a site directory it made.
_SEAL_ROOTS: Sequence[str] | None = None

_LEN = struct.Struct("<Q")

_SEAL_CACHE_SUBDIRECTORY = "mosaic_gpu_lowering_seal"
_SEAL_CACHE_VERSION = 1
_SEAL_CACHE_MAX_BYTES = 16 * 1024 * 1024
_RACY_CLEAN_MARGIN_NS = 100_000_000
_COARSE_RACY_CLEAN_MARGIN_NS = 1_100_000_000

EXTENSION_SUFFIXES = (".so", ".pyd", ".dylib")


class Origin(enum.Enum):
  """Whose code a module is."""
  # A Python file of the sealed installation: its code is what RECORD hashes.
  SEALED = "sealed"
  # A compiled module of the sealed installation (or one inside it): bytes RECORD hashes.
  EXTENSION = "extension"
  # The interpreter's and its standard library: the Python version is in every key.
  STANDARD = "standard"
  # A file of a distribution JAX itself requires (`DEPENDENCIES`): its version is
  # in the key. Another installed package's code is a user's (UNKNOWN): the key
  # names a class of it by its name and fields alone, not by what its methods
  # read, which the lowering may call.
  THIRD_PARTY = "third party"
  # A Python file of a package the process declares sealed by its source
  # (`SOURCES_VARIABLE`): the digest of its whole tree is in the identity.
  SOURCE = "source"
  # Anything else: a file of the user's, a module made at run time.
  UNKNOWN = "unknown"


SOURCES_VARIABLE = "JAX_PALLAS_LOWERING_CACHE_SOURCES"
"""The environment variable that names the packages a process declares sealed by
their source: their top-level names, separated by commas."""

DEPENDENCIES = frozenset({"numpy", "ml-dtypes"})
"""The installed distributions, by normalized name, whose classes and functions a
key may name by their module and version: those JAX's lowering takes values of."""


class Unsealed(Exception):
  """The code this lowering runs is not the sealed installation's."""


class NotSealed(Exception):
  """A function, a class or a piece of code is not the sealed installation's."""


def _framed(*parts: bytes) -> bytes:
  return b"".join(_LEN.pack(len(p)) + p for p in parts)


class Seal:
  """The installed code's identity, or why it has none."""

  def __init__(
      self, digest: bytes | None, reason: str | None, files: dict[str, str],
      seconds: float, file_count: int, byte_count: int,
      hashes: dict[str, str] | None = None,
      verified_modules: frozenset[str] = frozenset(),
      sources: dict[str, tuple[str, str]] | None = None,
      source_digests: dict[str, bytes] | None = None,
      hashed_file_count: int | None = None,
  ):
    # The sha256 of the distributions' RECORDs; None if unsealed.
    self.digest = digest
    # Why it is unsealed.
    self.reason = reason
    # The installed files RECORD lists, as hashed, each by the name RECORD gives
    # it (relative to the directory the distribution is installed in).
    self.files = files
    # What sealing cost this process, and what it hashed.
    self.seconds = seconds
    self.file_count = file_count
    self.byte_count = byte_count
    self.hashed_file_count = (
        file_count if hashed_file_count is None else hashed_file_count
    )
    # The sha256 RECORD lists for each file, by the name it gives it.
    self._hashes = hashes or {}
    # The loaded modules whose files were checked against RECORD, and the lock
    # that keeps two threads from checking one.
    self._verified = set(verified_modules)
    self._verify_lock = threading.Lock()
    self._relative: dict[str, str | None] = {}
    self._source_of: dict[str, tuple[str, str] | None] = {}
    # The declared source packages' files (`SOURCES_VARIABLE`), each by its path
    # to its package and its name in it, and each package's tree digest.
    self._sources = sources or {}
    # Their paths' trailing components (`_source_suffixes`), made at first ask.
    self._suffixes: frozenset[str] | None = None
    self.source_digests = source_digests or {}
    # By id, with the code kept, as code objects compare by value and not by file.
    self._code_identities: dict[int, tuple[types.CodeType, bytes]] = {}
    # What a module is, by name and the module the name was found to be.
    self._origins: dict[tuple[str, int], tuple[Origin, tuple[str, str] | None]] = {}

  # -- files

  def relative(self, file: str | None) -> str | None:
    """The name RECORD gives `file`, if it is one of the sealed installation's files."""
    if not file:
      return None
    if file not in self._relative:
      self._relative[file] = (
          self.files.get(os.path.normpath(file))
          or self.files.get(os.path.realpath(file))
      )
    return self._relative[file]

  def holds(self, file: str | None) -> bool:
    return self.relative(file) is not None

  def source(self, file: str | None) -> tuple[str, str] | None:
    """The declared source package `file` is of and its name in it, if any.

    Read for every primitive a key's jaxpr binds, so it is answered once a
    file: resolving a path's links was 0.15 of a 0.48 s key. Asked of every
    loaded module's file by a holder scan, where most files are of no declared
    package: one whose path cannot resolve to a declared one
    (`_may_be_source`) is answered without resolving it."""
    if not file:
      return None
    if file not in self._source_of:
      found = self._sources.get(os.path.normpath(file))
      if found is None and self._may_be_source(file):
        found = self._sources.get(os.path.realpath(file))
      self._source_of[file] = found
    return self._source_of[file]

  def _may_be_source(self, file: str) -> bool:
    """Whether `file`'s resolved path may be a declared source's file (one of
    `_sources`' paths), answered as resolving it reads it, now.

    Resolving appends each component that is no link as it is, so a resolved
    path ends in the trailing components of `file` that are no links. Those are
    read from its end, one ``lstat`` each, and the first suffix no declared path
    ends in answers that it is none (most files: their name, or their
    directory's and their name); resolving a path looks up every component, a
    system call each handing the GIL to the threads tracing beside a holder scan
    (a 4,800-module compile ahead's scan resolved 3,429 files, 0.22 s quiet). A
    link, a component the system cannot read (resolving reads the links before
    it one at a time), or a path other than an exact absolute string of plain
    components, is resolved. What is kept between calls is the declared paths'
    suffixes alone, which do not change. A process declaring no package answers
    an exact string without reading the file system.

    The components before the first rejected suffix are read as the system reads
    them, which is as resolving reads them through ordinary links but not
    through a "magic" one (Linux's ``/proc/<pid>/fd/<n>`` and its kin, which the
    system follows to the open file and resolving to the link's text): a file
    reached through such a link whose directory another mount now covers may be
    answered as the open file's. A module's file is the path its import found on
    ``sys.path``."""
    if type(file) is not str or os.path is not posixpath:
      return True
    if not self._sources:
      return False
    parts = file.split("/")
    if parts[0] or any(part in ("", ".", "..") for part in parts[1:]):
      return True
    suffixes = self._source_suffixes()
    suffix = ""
    for end in range(len(parts) - 1, 0, -1):
      try:
        mode = os.lstat("/".join(parts[:end + 1])).st_mode
      except (OSError, ValueError):
        # Read through the links before it, which resolving reads one at a
        # time: a path the system cannot read (too many links, a missing
        # component) may still resolve.
        return True
      if stat.S_ISLNK(mode):
        return True
      suffix = f"/{parts[end]}{suffix}"
      if suffix not in suffixes:
        return False
    return True

  def _source_suffixes(self) -> frozenset[str]:
    """Every trailing run of components of the declared sources' paths, each
    as ``/a/b``: what `_may_be_source` reads a file's path's end against."""
    if self._suffixes is None:
      found = set()
      for path in self._sources:
        parts = path.split("/")
        for start in range(1, len(parts)):
          found.add("/" + "/".join(parts[start:]))
      self._suffixes = frozenset(found)
    return self._suffixes

  def source_identity(self, package: str) -> bytes:
    """A declared source package's identity: its name and its tree's digest."""
    return _framed(b"source", package.encode(), self.source_digests[package])

  def module_origin(self, name: str) -> tuple[Origin, tuple[str, str] | None]:
    """Whose code the module `name` is, and the distribution (name, version) if
    it is another one's."""
    module = sys.modules.get(name)
    if module is None:
      return Origin.UNKNOWN, None
    key = (name, id(module))
    found = self._origins.get(key)
    if found is None:
      found = self._origins[key] = self._origin(name, module)
    return found

  def _origin(self, name: str, module: types.ModuleType):
    file = getattr(module, "__file__", None)
    top = name.partition(".")[0]
    if file is None:
      if name in sys.builtin_module_names or top in sys.stdlib_module_names:
        return Origin.STANDARD, None
      # A submodule an extension module made (nanobind's `ir` of `_mlir`): the
      # origin of the module it is in. A module with no file inside a Python
      # package is one that was made at run time.
      parent = name.rpartition(".")[0]
      if parent:
        origin, dist = self.module_origin(parent)
        if origin is Origin.EXTENSION:
          return origin, dist
      return Origin.UNKNOWN, None
    if self.holds(file):
      return (Origin.EXTENSION if file.endswith(EXTENSION_SUFFIXES)
              else Origin.SEALED), None
    source = self.source(file)
    if source is not None:
      return Origin.SOURCE, (source[0], self.source_digests[source[0]].hex())
    if top in sys.stdlib_module_names and _in_standard_library(file):
      return Origin.STANDARD, None
    dist = _distribution_of(top, file)
    if dist is not None and _normalize_distribution(dist[0]) in DEPENDENCIES:
      return Origin.THIRD_PARTY, dist
    return Origin.UNKNOWN, None

  def verify_loaded(self) -> None:
    """Checks the modules loaded since the last check against RECORD.

    Sealing checks every file the installation lists and the modules loaded at
    the time. A jax or jaxlib module loaded after that (a lazy import, or one the
    process was made to find in its path) is as much code a lowering runs: it must
    be a file RECORD lists, as RECORD lists it. Raises Unsealed if it is not.
    """
    with self._verify_lock:
      for name, module in list(sys.modules.items()):
        if name in self._verified:
          continue
        file = getattr(module, "__file__", None)
        if name.partition(".")[0] not in SEALED_MODULE_ROOTS or file is None:
          self._verified.add(name)
          continue
        relative = self.relative(file)
        if relative is None:
          raise Unsealed(
              f"module {name} was loaded after sealing from {file}, which no"
              " installed RECORD lists")
        problem, _ = _hash_file((file, self._hashes[relative]))
        if problem is not None:
          raise Unsealed(f"module {name} was loaded after sealing: {problem}")
        self._verified.add(name)

  # -- code

  def _constant(self, value: Any) -> bytes:
    t = type(value)
    if value is None:
      return b"N"
    if t is bool:
      return b"B1" if value else b"B0"
    if t is int:
      return b"I" + str(value).encode()
    if t is float:
      return b"F" + struct.pack("<d", value)
    if t is complex:
      return b"C" + struct.pack("<dd", value.real, value.imag)
    if t is str:
      return b"S" + value.encode("utf-8", "surrogatepass")
    if t is bytes:
      return b"Y" + value
    if value is Ellipsis:
      return b"E"
    if t is tuple:
      return b"T" + _framed(*(self._constant(v) for v in value))
    if t is frozenset:
      return b"Z" + _framed(*sorted(self._constant(v) for v in value))
    if t is types.CodeType:
      return b"K" + self.code_identity(value)
    raise NotSealed(f"a code constant of the type {t.__qualname__} has no identity")

  def code_identity(self, code: types.CodeType) -> bytes:
    """What the code object is: where in which sealed file, and what it does.

    The file it is of (relative to its distribution), the line it starts at and
    its name say which definition of the file it is; a hash of everything it
    does (bytecode, constants, the names it reads, its variables and exception
    table, nested code included) says it is the one that file defines, and tells
    two lambdas of one line apart.
    """
    memo = self._code_identities.get(id(code))
    if memo is not None and memo[0] is code:
      return memo[1]
    relative = self.relative(code.co_filename)
    if relative is not None:
      where = relative.encode()
    elif (source := self.source(code.co_filename)) is not None:
      where = self.source_identity(source[0]) + source[1].encode()
    else:
      raise NotSealed(
          f"{code.co_qualname} is defined in {code.co_filename}, which the"
          " sealed installation does not hold"
      )
    body = hashlib.sha256()
    body.update(_framed(
        code.co_qualname.encode(),
        str((code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
             code.co_flags)).encode(),
        code.co_code,
        self._constant(code.co_names),
        self._constant(code.co_varnames),
        self._constant(code.co_freevars),
        self._constant(code.co_cellvars),
        code.co_exceptiontable,
        self._constant(code.co_consts),
    ))
    identity = _framed(
        where, str(code.co_firstlineno).encode(), code.co_name.encode(),
        body.digest(),
    )
    self._code_identities[id(code)] = (code, identity)
    return identity

  def function_identity(self, fn: types.FunctionType) -> bytes:
    """The identity of a function, by the file it is defined in.

    A function of a file of the sealed installation is its code
    (`code_identity`). One of the standard library or of a distribution JAX
    requires (`DEPENDENCIES`) is named by the module that owns it (the
    distribution's version is part of every key). One of a declared source
    package is its code, with the package's tree digest. Any other (a function a
    user wrote, installed or not, code made at run time) has none.
    """
    code = fn.__code__
    if self.holds(code.co_filename) or self.source(code.co_filename):
      return self.code_identity(code)
    module = fn.__module__ or ""
    if _in_standard_library(code.co_filename) and (
        module.partition(".")[0] in sys.stdlib_module_names):
      return _framed(b"standard", module.encode(), fn.__qualname__.encode())
    dist = _distribution_of(module.partition(".")[0], code.co_filename)
    if dist is not None and _normalize_distribution(dist[0]) in DEPENDENCIES:
      return _framed(
          b"installed", dist[0].encode(), dist[1].encode(), module.encode(),
          fn.__qualname__.encode(), str(code.co_firstlineno).encode())
    raise NotSealed(
        f"{code.co_qualname} is defined in {code.co_filename}, which is no file"
        " of the sealed installation, the standard library or a distribution JAX"
        " requires"
    )

  # -- classes

  def class_identity(self, cls: type) -> bytes:
    """The identity of a class, by the module that owns it.

    A class is named by its module and its qualified name, and is the object its
    module holds under that name. Its module must be a file of the sealed
    installation (the class is then the code the seal hashes), a compiled module
    of it, the standard library or a distribution JAX requires (`DEPENDENCIES`,
    whose version is part of every key). A class a user defined (its module is
    one of theirs, installed or not, but a declared source package's, whose tree
    digest is in its identity), one made inside a function, or one that its
    module does not hold under its name has no identity.
    """
    qualname = cls.__qualname__
    module = sys.modules.get(cls.__module__)
    if module is None:
      raise NotSealed(f"the class {cls.__module__}.{qualname} is of no loaded module")
    origin, dist = self.module_origin(cls.__module__)
    if origin is Origin.UNKNOWN:
      raise NotSealed(
          f"the class {cls.__module__}.{qualname} is of a module that is no file of"
          " the sealed installation, the standard library or a distribution JAX"
          " requires"
      )
    if origin is not Origin.EXTENSION:
      # (A class of a compiled module may be called what its Python wrapper
      # replaced it with: it is named by what the module says.)
      found: Any = module
      for part in qualname.split("."):
        found = getattr(found, part, None)
      if found is not cls:
        raise NotSealed(
            f"the class {cls.__module__}.{qualname} is not the object that module"
            " holds under that name"
        )
    return _framed(
        origin.value.encode(), f"{cls.__module__}:{qualname}".encode(),
        *((dist[0].encode(), dist[1].encode()) if dist else ()))


def _in_standard_library(file: str) -> bool:
  standard = os.path.realpath(sysconfig.get_paths()["stdlib"]) + os.sep
  return os.path.realpath(file).startswith(standard)


_DISTRIBUTIONS: dict[str, list[str]] | None = None
_DISTRIBUTION_FILES: dict[str, set[str]] = {}
_DISTRIBUTION_VERSIONS: dict[str, str] = {}


def _is_file_of_distribution(dist: str, file: str) -> bool:
  """Whether the installed distribution `dist` lists `file` (or a file that is it)."""
  files = _DISTRIBUTION_FILES.get(dist)
  if files is None:
    d = importlib.metadata.distribution(dist)
    files = {
        os.path.realpath(str(d.locate_file(f))) for f in d.files or ()
    }
    _DISTRIBUTION_FILES[dist] = files
    _DISTRIBUTION_VERSIONS[dist] = d.version
  return os.path.realpath(file) in files


def _distribution_of(top: str, file: str) -> tuple[str, str] | None:
  """The installed distribution that lists `file` of the package `top`, and its version."""
  global _DISTRIBUTIONS
  if _DISTRIBUTIONS is None:
    _DISTRIBUTIONS = dict(importlib.metadata.packages_distributions())
  for dist in _DISTRIBUTIONS.get(top, ()):
    if _is_file_of_distribution(dist, file):
      return dist, _DISTRIBUTION_VERSIONS[dist]
  return None


def _normalize_distribution(name: str) -> str:
  return re.sub(r"[-_.]+", "-", name).lower()


def _b64(digest: bytes) -> str:
  return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _hash_file(item: tuple[str, str]) -> tuple[str | None, int]:
  path, expected = item
  try:
    with open(path, "rb") as f:
      digest = hashlib.file_digest(f, "sha256").digest()
      size = f.tell()
  except OSError as e:
    return f"{path}: cannot be read ({e.strerror})", 0
  if _b64(digest) != expected:
    return f"{path}: its sha256 is not the one RECORD lists", size
  return None, size


_StatCacheEntry = tuple[str, str, int, int, int, int, int]


def _racy_clean_margin_ns(mtime_ns: int, ctime_ns: int) -> int:
  # Filesystems with 1-second timestamp granularity yield exact-second stamps;
  # require a >1s quiet window there instead of the sub-second jiffy margin.
  if mtime_ns % 1_000_000_000 == 0 and ctime_ns % 1_000_000_000 == 0:
    return _COARSE_RACY_CLEAN_MARGIN_NS
  return _RACY_CLEAN_MARGIN_NS


def _is_stat_settled(st: os.stat_result, before_ns: int) -> bool:
  margin = _racy_clean_margin_ns(st.st_mtime_ns, st.st_ctime_ns)
  cutoff = before_ns - margin
  return st.st_mtime_ns < cutoff and st.st_ctime_ns < cutoff


def _stat_tuple(st: os.stat_result) -> tuple[int, int, int, int, int]:
  return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _lstat_regular(path: str) -> os.stat_result | None:
  try:
    st = os.lstat(path)
  except OSError:
    return None
  return st if stat.S_ISREG(st.st_mode) else None


def _resolve_path(
    path: str,
    lst: os.stat_result | None,
    parent_cache: dict[str, str],
) -> str:
  if lst is not None:
    parent, base = os.path.split(path)
    if parent and base not in ("", ".", ".."):
      real_parent = parent_cache.get(parent)
      if real_parent is None:
        real_parent = parent_cache[parent] = os.path.realpath(parent)
      return os.path.join(real_parent, base)
  return os.path.realpath(path)


def _read_distribution_record(
    name: str, dist: importlib.metadata.Distribution
) -> tuple[bytes, list[tuple[str, str, str]], str, str | None]:
  """Reads a distribution's RECORD bytes and sha256 entries once."""
  raw_path = getattr(dist, "_path", None)
  if (
      isinstance(dist, importlib.metadata.PathDistribution)
      and isinstance(raw_path, (str, os.PathLike))
  ):
    dist_info = os.fspath(raw_path)
    if os.path.basename(dist_info).endswith(".dist-info"):
      site_root = os.path.dirname(dist_info)
      record_path = os.path.join(dist_info, "RECORD")
      try:
        with open(record_path, "rb") as f:
          record = f.read()
      except FileNotFoundError:
        return (
            b"", [], site_root,
            f"{name} has no RECORD (an editable or source install)",
        )
      except OSError as e:
        return b"", [], site_root, f"{name}'s RECORD cannot be read ({e.strerror})"
      try:
        text = record.decode("utf-8")
      except UnicodeDecodeError:
        return b"", [], site_root, f"{name}'s RECORD is not valid UTF-8"
      record_rows = 0
      parsed: list[tuple[str, str, str]] = []
      for row in csv.reader(text.splitlines()):
        if not row:
          continue
        rel_raw = row[0]
        rel_posix = rel_raw.replace("\\", "/")
        if (
            posixpath.basename(rel_posix) == "RECORD"
            and posixpath.basename(posixpath.dirname(rel_posix)).endswith(".dist-info")
        ):
          record_rows += 1
        hash_spec = row[1] if len(row) > 1 else ""
        if not hash_spec:
          continue
        mode, sep, value = hash_spec.partition("=")
        if not sep or mode != "sha256":
          return (
              b"", [], site_root,
              f"{name}'s RECORD lists {mode} for {rel_posix}",
          )
        path = os.path.join(site_root, rel_raw)
        parsed.append((path, rel_posix, value))
      if record_rows != 1:
        return (
            b"", [], site_root,
            f"{name} has no RECORD (an editable or source install)",
        )
      if not parsed:
        return b"", [], site_root, f"{name}'s RECORD lists no file hashes"
      return record, parsed, site_root, None

  files = dist.files
  records = [
      f for f in files or ()
      if f.name == "RECORD" and f.parent.name.endswith(".dist-info")
  ]
  if len(records) != 1:
    return (
        b"", [], "",
        f"{name} has no RECORD (an editable or source install)",
    )
  record_loc = dist.locate_file(records[0])
  try:
    record = record_loc.read_bytes()
  except OSError as e:
    return b"", [], "", f"{name}'s RECORD cannot be read ({e.strerror})"
  site_root = os.path.dirname(os.path.dirname(str(record_loc)))
  parsed = []
  for f in files or ():
    if f.hash is None:
      continue
    if f.hash.mode != "sha256":
      return b"", [], site_root, f"{name}'s RECORD lists {f.hash.mode} for {f}"
    parsed.append((str(dist.locate_file(f)), f.as_posix(), f.hash.value))
  if not parsed:
    return b"", [], site_root, f"{name}'s RECORD lists no file hashes"
  return record, parsed, site_root, None


def _seal_cache_path(
    cache_dir: str,
    manifest_digest: bytes,
    dist_roots: Sequence[tuple[str, str]],
) -> str:
  key = hashlib.sha256()
  key.update(_framed(
      f"v{_SEAL_CACHE_VERSION}".encode(),
      manifest_digest,
      platform.node().encode("utf-8", "surrogatepass"),
  ))
  for dist_name, root in dist_roots:
    real_root = os.path.realpath(root) if root else ""
    try:
      st = os.stat(real_root) if real_root else None
      root_id = f"{st.st_dev}:{st.st_ino}" if st is not None else ""
    except OSError:
      root_id = ""
    key.update(_framed(
        dist_name.encode(),
        root.encode("utf-8", "surrogatepass"),
        real_root.encode("utf-8", "surrogatepass"),
        root_id.encode(),
    ))
  return os.path.join(
      cache_dir,
      _SEAL_CACHE_SUBDIRECTORY,
      f"v{_SEAL_CACHE_VERSION}-{key.hexdigest()[:32]}.json",
  )


def _load_seal_cache(
    path: str, manifest_hex: str
) -> dict[str, _StatCacheEntry]:
  try:
    with open(path, "rb") as f:
      raw = f.read(_SEAL_CACHE_MAX_BYTES + 1)
    if len(raw) > _SEAL_CACHE_MAX_BYTES:
      return {}
    doc = json.loads(raw)
  except (OSError, ValueError, TypeError, RecursionError):
    return {}
  if (
      not isinstance(doc, dict)
      or doc.get("version") != _SEAL_CACHE_VERSION
      or doc.get("manifest") != manifest_hex
  ):
    return {}
  raw_entries = doc.get("entries")
  if not isinstance(raw_entries, dict):
    return {}
  loaded: dict[str, _StatCacheEntry] = {}
  for entry_path, values in raw_entries.items():
    if (
        isinstance(entry_path, str)
        and isinstance(values, list)
        and len(values) == 7
        and isinstance(values[0], str)
        and isinstance(values[1], str)
        and all(type(v) is int for v in values[2:])
    ):
      loaded[entry_path] = (
          values[0], values[1], values[2], values[3],
          values[4], values[5], values[6],
      )
  return loaded


def _write_seal_cache(
    path: str,
    manifest_hex: str,
    entries: dict[str, _StatCacheEntry],
) -> None:
  directory = os.path.dirname(path)
  tmp = os.path.join(
      directory,
      f".{os.path.basename(path)}.{os.getpid()}.{threading.get_ident()}"
      f".{time.monotonic_ns()}.tmp",
  )
  payload = json.dumps(
      {
          "version": _SEAL_CACHE_VERSION,
          "manifest": manifest_hex,
          "entries": {k: list(v) for k, v in entries.items()},
      },
      sort_keys=True,
      separators=(",", ":"),
  ).encode("utf-8")
  try:
    os.makedirs(directory, exist_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
      with os.fdopen(fd, "wb") as f:
        f.write(payload)
    except BaseException:
      try:
        os.unlink(tmp)
      except OSError:
        pass
      raise
    os.replace(tmp, path)
  except OSError:
    try:
      os.unlink(tmp)
    except OSError:
      pass


def _verify_and_stat(
    item: tuple[str, str, str, int],
) -> tuple[str | None, int, _StatCacheEntry | None]:
  path, expected, real_path, hash_start_ns = item
  before = _lstat_regular(path)
  problem, size = _hash_file((path, expected))
  if problem is not None:
    return problem, size, None
  after = _lstat_regular(path)
  if (
      before is not None
      and after is not None
      and _stat_tuple(before) == _stat_tuple(after)
      and before.st_size == size
      and _is_stat_settled(before, hash_start_ns)
  ):
    return None, size, (
        expected,
        real_path,
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
  return None, size, None


def _compute_seal(cache_dir: str | None = None) -> Seal:
  start = time.perf_counter()

  def unsealed(reason: str) -> Seal:
    return Seal(None, reason, {}, time.perf_counter() - start, 0, 0, hashed_file_count=0)

  roots = _SEAL_ROOTS
  found = (
      importlib.metadata.distributions()
      if roots is None
      else importlib.metadata.distributions(path=list(roots))
  )
  dists: dict[str, importlib.metadata.Distribution] = {}
  for dist in found:
    name = dist.metadata["Name"]
    if name is None:
      continue
    normalized = _normalize_distribution(name)
    if _SEALED_DISTRIBUTIONS.match(normalized) and normalized not in dists:
      dists[normalized] = dist
  for required in _REQUIRED_DISTRIBUTIONS:
    if required not in dists:
      return unsealed(f"no installed distribution {required!r}")

  manifest = hashlib.sha256()
  entries: list[tuple[str, str]] = []
  names: dict[str, str] = {}
  dist_roots: list[tuple[str, str]] = []
  for name in sorted(dists):
    record, parsed, site_root, problem = _read_distribution_record(name, dists[name])
    if problem is not None:
      return unsealed(problem)
    dist_roots.append((name, site_root))
    manifest.update(name.encode())
    manifest.update(b"\0")
    manifest.update(_LEN.pack(len(record)))
    manifest.update(record)
    for path, rel_posix, expected in parsed:
      entries.append((path, expected))
      names[path] = rel_posix

  manifest_digest = manifest.digest()
  manifest_hex = manifest_digest.hex()
  cache_path = (
      _seal_cache_path(cache_dir, manifest_digest, dist_roots)
      if cache_dir else None
  )
  cached_entries = (
      _load_seal_cache(cache_path, manifest_hex) if cache_path else {}
  )

  check_start_ns = time.time_ns()
  parent_cache: dict[str, str] = {}
  real_paths: dict[str, str] = {}
  to_hash: list[tuple[str, str, str, int]] = []
  next_cache_entries: dict[str, _StatCacheEntry] = {}
  total_bytes = 0

  for path, expected in entries:
    lst = _lstat_regular(path)
    real_path = _resolve_path(path, lst, parent_cache)
    real_paths[path] = real_path
    cached = cached_entries.get(path)
    if (
        cached is not None
        and lst is not None
        and cached[0] == expected
        and cached[1] == real_path
        and cached[2:] == _stat_tuple(lst)
        and _is_stat_settled(lst, check_start_ns)
    ):
      total_bytes += lst.st_size
      next_cache_entries[path] = cached
    else:
      to_hash.append((path, expected, real_path, 0))

  hashed_file_count = len(to_hash)
  if to_hash:
    hash_start_ns = time.time_ns()
    work = [(p, e, r, hash_start_ns) for p, e, r, _ in to_hash]
    if len(work) == 1:
      problem, size, cache_record = _verify_and_stat(work[0])
      total_bytes += size
      if problem is not None:
        return unsealed(problem)
      if cache_record is not None:
        next_cache_entries[work[0][0]] = cache_record
    else:
      workers = min(8, os.cpu_count() or 1)
      with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for (path, _, _, _), (problem, size, cache_record) in zip(
            work, pool.map(_verify_and_stat, work)
        ):
          total_bytes += size
          if problem is not None:
            return unsealed(problem)
          if cache_record is not None:
            next_cache_entries[path] = cache_record

  if (
      cache_path is not None
      and next_cache_entries
      and next_cache_entries != cached_entries
  ):
    _write_seal_cache(cache_path, manifest_hex, next_cache_entries)

  sealed_files: dict[str, str] = {}
  hashes: dict[str, str] = {}
  for path, expected in entries:
    rel = names[path]
    sealed_files[os.path.normpath(path)] = rel
    sealed_files[real_paths[path]] = rel
    hashes[rel] = expected
  verified = set()
  for name, module in list(sys.modules.items()):
    verified.add(name)
    if name.partition(".")[0] not in SEALED_MODULE_ROOTS:
      continue
    file = getattr(module, "__file__", None)
    if file is None:
      continue
    if (
        os.path.normpath(file) not in sealed_files
        and os.path.realpath(file) not in sealed_files
    ):
      return unsealed(
          f"module {name} is {file}, which no installed RECORD lists"
      )
  sources, source_digests, problem = _sources(
      os.environ.get(SOURCES_VARIABLE, ""))
  if problem is not None:
    return unsealed(problem)
  return Seal(
      manifest_digest, None, sealed_files,
      time.perf_counter() - start, len(entries), total_bytes,
      hashes, frozenset(verified), sources=sources, source_digests=source_digests,
      hashed_file_count=hashed_file_count,
  )


def _sources(declared: str) -> tuple[dict[str, tuple[str, str]], dict[str, bytes], str | None]:
  """The declared source packages' files and tree digests (`SOURCES_VARIABLE`).

  Each package is found where an import would find it; its every Python file is
  hashed, and its digest is the hash of its files' names and hashes in order. A
  package that is declared and not found, a namespace package (no one tree), or
  one holding a file that cannot be read, is a declaration the process cannot
  keep, and unseals it.
  """
  files: dict[str, tuple[str, str]] = {}
  digests: dict[str, bytes] = {}
  for package in sorted({p.strip() for p in declared.split(",") if p.strip()}):
    spec = importlib.util.find_spec(package)
    locations = list(spec.submodule_search_locations or ()) if spec else []
    if spec is None or spec.origin is None or len(locations) != 1:
      return {}, {}, (
          f"the declared source package {package!r} is no one importable tree")
    root = os.path.realpath(locations[0])
    tree = hashlib.sha256()
    for directory, subdirectories, names in os.walk(root):
      subdirectories.sort()
      for name in sorted(names):
        if not name.endswith(".py"):
          continue
        path = os.path.join(directory, name)
        relative = os.path.relpath(path, root).replace(os.sep, "/")
        try:
          with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).digest()
        except OSError as error:
          # A file of the package that cannot be read (unreadable, gone, a
          # dangling link) states no code: the declaration cannot be kept, and
          # the process lowers uncached, as for a package no import finds.
          return {}, {}, (
              f"the declared source package {package!r} holds {relative!r},"
              f" which cannot be read: {error}")
        tree.update(_framed(relative.encode(), digest))
        files[os.path.normpath(path)] = (package, relative)
        files[os.path.realpath(path)] = (package, relative)
    digests[package] = tree.digest()
  return files, digests, None


_lock = threading.RLock()
_seal: Seal | None = None


def seal(cache_dir: str | None = None) -> Seal:
  """The process's code identity, computed on first use.

  What it cannot establish (a file that differs or cannot be read, no RECORD) is
  the seal's own reason, and is remembered. An error of the sealing itself is not
  one the installation has, and propagates.
  """
  global _seal
  with _lock:
    if _seal is None:
      _seal = _compute_seal(cache_dir=cache_dir)
    return _seal
