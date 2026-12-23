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

"""Discovery, SHA-256 digesting, and dynamic loading of `librime_xla.so`."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import pathlib
import threading

RIME_XLA_ABI_VERSION = 4
_LIB_FILENAME = "librime_xla.so"
_LOADED_PATH_ENV = "_JAX_RIME_XLA_LOADED_PATH"
_ABSENT_SENTINEL = "none"

_lock = threading.Lock()
_loaded = False
_loaded_handle: ctypes.CDLL | None = None
_loaded_digest: str | None = None


def _canonical_path(raw: str | pathlib.Path) -> pathlib.Path:
  """Returns an absolute canonical path so `./lib.so` never collapses to bare `lib.so`."""
  return pathlib.Path(os.path.abspath(os.fspath(raw))).resolve(strict=False)


def find_rime_xla_library() -> tuple[pathlib.Path | None, bool]:
  """Locates `librime_xla.so` without importing `rime`.

  Returns `(canonical_path, explicit)` where `explicit` is True when configured
  via `RIME_XLA_LIB_PATH` (so a missing file is a hard error rather than absent).
  """
  env_path = os.environ.get("RIME_XLA_LIB_PATH")
  if env_path:
    return _canonical_path(env_path), True

  spec = importlib.util.find_spec("rime")
  if spec is None:
    return None, False

  search_dirs: list[pathlib.Path] = []
  if spec.submodule_search_locations:
    search_dirs.extend(pathlib.Path(p) for p in spec.submodule_search_locations)
  elif spec.origin:
    search_dirs.append(pathlib.Path(spec.origin).parent)

  for directory in search_dirs:
    candidate = directory / _LIB_FILENAME
    if candidate.is_file():
      return _canonical_path(candidate), False
  return None, False


def _hash_library_bytes(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rime_xla() -> str | None:
  """Loads `librime_xla.so` with `RTLD_NOW | RTLD_LOCAL` and verifies its ABI.

  Pins the exact loaded canonical absolute path (tagged with current PID) in
  `_JAX_RIME_XLA_LOADED_PATH` so XLA's `RTLD_NOLOAD` binds strictly to the exact
  hashed binary without ever falling back to basename search or trusting an
  inherited subprocess value.

  Returns the hex SHA-256 digest of the loaded library bytes, or `None` when
  `librime_xla.so` is not installed and `RIME_XLA_LIB_PATH` is unset. Never
  calls `dlclose`.
  """
  global _loaded, _loaded_handle, _loaded_digest
  with _lock:
    if _loaded:
      return _loaded_digest

    # Clear any value inherited from a parent process before resolving for this PID.
    os.environ.pop(_LOADED_PATH_ENV, None)

    path, explicit = find_rime_xla_library()
    if path is None:
      os.environ[_LOADED_PATH_ENV] = f"{os.getpid()}:{_ABSENT_SENTINEL}"
      _loaded = True
      _loaded_digest = None
      return None

    if not path.is_file():
      raise RuntimeError(
          f"RIME_XLA_LIB_PATH points to missing library: {path}"
      )

    digest = _hash_library_bytes(path)
    mode = getattr(os, "RTLD_NOW", 0) | getattr(os, "RTLD_LOCAL", 0)
    try:
      handle = ctypes.CDLL(str(path), mode=mode)
    except OSError as exc:
      raise RuntimeError(
          f"Failed to load librime_xla.so from {path}: {exc}"
      ) from exc

    try:
      abi_fn = handle.rime_xla_abi_version
    except AttributeError as exc:
      raise RuntimeError(
          f"librime_xla.so at {path} does not export rime_xla_abi_version"
      ) from exc

    abi_fn.argtypes = ()
    abi_fn.restype = ctypes.c_uint32
    abi = int(abi_fn())
    if abi != RIME_XLA_ABI_VERSION:
      raise RuntimeError(
          f"librime_xla.so at {path} has ABI version {abi}, "
          f"expected {RIME_XLA_ABI_VERSION}"
      )

    os.environ[_LOADED_PATH_ENV] = f"{os.getpid()}:{path}"
    _loaded_handle = handle
    _loaded_digest = digest
    _loaded = True
    return _loaded_digest


def rime_xla_digest() -> str:
  """Returns the pinned SHA-256 hex digest of `librime_xla.so`, or `'none'`.

  Loads and pins `librime_xla.so` on first call so multi-host distributed init
  and CUDA plugin build keys always observe the exact same loaded library.
  """
  digest = load_rime_xla()
  return digest if digest is not None else "none"
