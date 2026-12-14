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
"""A provider of Pallas Triton lowerings made elsewhere.

Lowering a kernel to a Triton module takes about a second, and a program lowers
its kernels again in every process. A provider set with ``set_provider`` is
asked for each kernel's lowering before it is made (``Provider.lookup``) and
handed each one made (``Provider.store``), as an artifact: the location-free
bytecode its custom call carries and its launch grid (``serialized``). What a
lowering is given is in its request (``Request``); which of it decides a
lowering, and whether one made by another process may stand for it, is the
provider's to say. With none set, every kernel is lowered as it is without one.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from typing import Protocol

from jax._src import core as jax_core
from jax._src.interpreters import mlir
from jax._src.pallas import core as pallas_core
from jax._src.pallas.triton import lowering


@dataclasses.dataclass(frozen=True, kw_only=True)
class Request:
  """A kernel's lowering as it is asked for: what the lowering is given. Its
  warps and stages are absent, as its call carries them and no lowering reads
  them."""

  name: str
  jaxpr: jax_core.Jaxpr
  grid_mapping: pallas_core.GridMapping
  platform: str
  compute_capability: int | None


class Provider(Protocol):

  def lookup(self, request: Request) -> bytes | None:
    """The artifact of the lowering ``request`` asks for, or None."""

  def store(self, request: Request, artifact: bytes) -> None:
    """Keeps ``artifact``, the lowering made for ``request``."""


_provider: Provider | None = None
_lock = threading.Lock()


def set_provider(provider: Provider | None) -> Provider | None:
  """Sets the process's provider (None: none), and returns the one it replaces."""
  global _provider
  with _lock:
    previous, _provider = _provider, provider
  return previous


_VERSION = 1


def serialized(grid: tuple[int, ...], bytecode: bytes) -> bytes:
  """A lowering as an artifact: a JSON header line holding its launch grid,
  then its location-free bytecode."""
  header = {"version": _VERSION, "grid": [int(g) for g in grid]}
  return json.dumps(header, sort_keys=True).encode() + b"\n" + bytecode


def deserialized(artifact: bytes) -> tuple[tuple[int, ...], bytes]:
  """The launch grid and bytecode an artifact holds. Raises ValueError for one
  of no known form."""
  line, newline, bytecode = artifact.partition(b"\n")
  try:
    header = json.loads(line) if newline else None
  except (ValueError, RecursionError) as e:
    raise ValueError("an artifact's header is not JSON") from e
  if not isinstance(header, dict) or header.get("version") != _VERSION:
    raise ValueError("an artifact of no known version")
  grid = header.get("grid")
  # A launch grid as a lowering makes it: at most three positive dimensions.
  if (not isinstance(grid, list) or len(grid) > 3 or not bytecode
      or not all(type(g) is int and g > 0 for g in grid)):
    raise ValueError("an artifact holds no launch grid and bytecode")
  return tuple(grid), bytecode


def _made(jaxpr, grid_mapping, platform, compute_capability, mlir_ctx
          ) -> tuple[tuple[int, ...], bytes]:
  """A kernel's launch grid and location-free bytecode, lowered here."""
  result = lowering.lower_jaxpr_to_triton_module(
      jaxpr, grid_mapping, platform, compute_capability, mlir_ctx=mlir_ctx
  )
  return (tuple(result.grid),
          mlir.location_free_bytecode(result.module.operation))


def lowered(
    jaxpr: jax_core.Jaxpr,
    grid_mapping: pallas_core.GridMapping,
    platform: str,
    compute_capability: int | None,
    mlir_ctx: mlir.ModuleContext,
) -> tuple[tuple[int, ...], bytes]:
  """A kernel's launch grid and location-free bytecode
  (``lowering.lower_jaxpr_to_triton_module``'s, written by
  ``mlir.location_free_bytecode``), its lowering asked of the process's
  provider first and handed to it once made."""
  provider = _provider
  if provider is None:
    return _made(jaxpr, grid_mapping, platform, compute_capability, mlir_ctx)
  request = Request(
      name=jaxpr.debug_info.func_name, jaxpr=jaxpr, grid_mapping=grid_mapping,
      platform=platform, compute_capability=compute_capability,
  )
  if (artifact := provider.lookup(request)) is not None:
    try:
      return deserialized(artifact)
    except ValueError:
      pass  # Lowered afresh, and the provider handed the lowering made.
  made = _made(jaxpr, grid_mapping, platform, compute_capability, mlir_ctx)
  provider.store(request, serialized(*made))
  return made
