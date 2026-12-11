# Copyright 2018 The JAX Authors.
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

# This module is largely a wrapper around `jaxlib` that performs version
# checking on import.

from __future__ import annotations

import gc
import importlib
import os
import pathlib
import re
from types import ModuleType


try:
  import jaxlib as jaxlib
except ModuleNotFoundError as err:
  raise ModuleNotFoundError(
    'jax requires jaxlib to be installed. See '
    'https://github.com/jax-ml/jax#installation for installation instructions.'
    ) from err

import jax.version as jax_version
from jax.version import _minimum_jaxlib_version as _minimum_jaxlib_version_str
try:
  import jaxlib.version  # noqa: F401
except Exception as err:
  # jaxlib is too old to have version number.
  msg = f'This version of jax requires jaxlib version >= {_minimum_jaxlib_version_str}.'
  raise ImportError(msg) from err


# Checks the jaxlib version before importing anything else.
# Returns the jaxlib version string.
def check_jaxlib_version(jax_version: str, jaxlib_version: str,
                         minimum_jaxlib_version: str) -> tuple[int, ...]:
  # Regex to match a dotted version prefix 0.1.23.456.789 of a PEP440 version.
  # PEP440 allows a number of non-numeric suffixes, which we allow also.
  # We currently do not allow an epoch.
  version_regex = re.compile(r"[0-9]+(?:\.[0-9]+)*")
  def _parse_version(v: str) -> tuple[int, ...]:
    m = version_regex.match(v)
    if m is None:
      raise ValueError(f"Unable to parse jaxlib version '{v}'")
    return tuple(int(x) for x in m.group(0).split('.'))

  _jax_version = _parse_version(jax_version)
  _minimum_jaxlib_version = _parse_version(minimum_jaxlib_version)
  _jaxlib_version = _parse_version(jaxlib_version)

  if _jaxlib_version < _minimum_jaxlib_version:
    msg = (f'jaxlib is version {jaxlib_version}, but this version '
           f'of jax requires version >= {minimum_jaxlib_version}.')
    raise RuntimeError(msg)

  if _jaxlib_version > _jax_version:
    raise RuntimeError(
        f'jaxlib version {jaxlib_version} is newer than and '
        f'incompatible with jax version {jax_version}. Please '
        'update your jax and/or jaxlib packages.')
  return _jaxlib_version


version_str = jaxlib.version.__version__
version = check_jaxlib_version(
  jax_version=jax_version.__version__,
  jaxlib_version=jaxlib.version.__version__,
  minimum_jaxlib_version=jax_version._minimum_jaxlib_version)

# Before importing any C compiled modules, first import the CPU
# feature guard module to verify that jaxlib was compiled in a way that only
# uses instructions that are present on this machine.
import jaxlib.cpu_feature_guard as cpu_feature_guard
cpu_feature_guard.check_cpu_features()

import jaxlib.xla_client as xla_client  # noqa: F401

# Jaxlib code is split between the Jax and the XLA repositories.
# Only for the internal usage of the JAX developers, we expose a version
# number that can be used to perform changes without breaking the main
# branch on the Jax github.
jaxlib_extension_version: int = getattr(xla_client, '_version', 0)
# TODO(phawkins): Simplify fallback and remove ifrt_version once the minimum
# jaxlib version defines _xla_version.
xla_version: int = getattr(
    xla_client, '_xla_version', getattr(xla_client, '_ifrt_version', 0)
)
ifrt_version: int = xla_version

import jaxlib.lapack as lapack  # noqa: F401
import jaxlib.utils as utils  # noqa: F401
import jaxlib._jax as _jax  # noqa: F401

# The frontend attribute a float add, subtract or multiply carries to round on
# its own, never contracted into a fused multiply-add, where this jaxlib's
# compilers honour it (its native build states it); None where they do not.
no_contract_attribute: str | None = getattr(_jax, "XLA_NO_CONTRACT_ATTRIBUTE", None)

import jaxlib._xla as _xla  # noqa: F401


import jaxlib.mlir._mlir_libs._jax_mlir_ext as jax_mlir_ext  # noqa: F401

donation_recovery: ModuleType | None
if jaxlib_extension_version >= 527:
  from jaxlib._jax import donation_recovery as donation_recovery  # noqa: F401
else:
  donation_recovery = None
from jaxlib._jax import guard_lib as guard_lib  # noqa: F401
from jaxlib._jax import jax_jit as jax_jit  # noqa: F401
from jaxlib._jax import pytree as pytree  # noqa: F401
from jaxlib._jax import Device as Device  # noqa: F401
from jaxlib import _profiler as _profiler  # noqa: F401
from jaxlib import _profile_data as _profile_data  # noqa: F401
_gpu_spec: ModuleType | None
if jaxlib_extension_version >= 532:
  from jaxlib import _gpu_spec as _gpu_spec  # noqa: F401
else:
  _gpu_spec = None

from jaxlib._jax import ffi as ffi  # noqa: F401
import jaxlib.plugin_support as plugin_support
import jaxlib.cpu_sparse as cpu_sparse  # noqa: F401
cpu_math: ModuleType | None
try:
  import jaxlib.cpu._math as cpu_math  # noqa: F401
except ImportError:
  cpu_math = None
cuda_math: ModuleType | None = plugin_support.import_from_plugin('cuda', '_math')
hip_math: ModuleType | None = plugin_support.import_from_plugin('rocm', '_math')

import jaxlib.weakref_lru_cache as weakref_lru_cache  # noqa: F401
import jaxlib._pretty_printer as _pretty_printer  # noqa: F401

import jaxlib._ifrt_proxy as ifrt_proxy  # noqa: F401

from jaxlib import _hlo as hlo  # noqa: F401


# XLA garbage collection: see https://github.com/jax-ml/jax/issues/14882
def _xla_gc_callback(*args):
  _jax.collect_garbage()
gc.callbacks.append(_xla_gc_callback)

cuda_versions: ModuleType | None
for pkg_name in ['jax_cuda13_plugin', 'jax_cuda12_plugin', 'jaxlib.cuda']:
  try:
    cuda_versions = importlib.import_module(
        f'{pkg_name}._versions'
    )
  except ImportError:
    cuda_versions = None
  else:
    break

import jaxlib.gpu_solver as gpu_solver  # noqa: F401
import jaxlib.gpu_sparse as gpu_sparse  # noqa: F401
import jaxlib.gpu_prng as gpu_prng  # noqa: F401
import jaxlib.gpu_linalg as gpu_linalg  # noqa: F401

import jaxlib.gpu_rnn as gpu_rnn  # noqa: F401
import jaxlib.gpu_triton as gpu_triton  # noqa: F401

import jaxlib.mosaic.python.mosaic_gpu as mosaic_gpu_dialect  # noqa: F401
import jaxlib.thunky.python.thunky as thunky_dialect  # noqa: F401

import jaxlib.mosaic.python.tpu as tpu  # noqa: F401

# TODO(rocm): check if we need the same for rocm.

def cuda_toolkit(cuda_major: int | None = None) -> str | None:
  """The CUDA toolkit for a CUDA plugin of `cuda_major` (12, 13; None where
  no plugin has selected one): CUDA_ROOT, Bazel's runfiles, or the NVIDIA
  package of that CUDA holding the assembler."""
  def _try_cuda_root_environment_variable() -> str | None:
    """Use `CUDA_ROOT` environment variable if set."""
    return os.environ.get('CUDA_ROOT', None)

  def _try_cuda_nvcc_import() -> str | None:
    """Try to import `cuda_nvcc` and get its path directly.

    If the pip package `nvidia-cuda-nvcc-cu11` is installed, it should have
    both of the things XLA looks for in the cuda path, namely `bin/ptxas` and
    `nvvm/libdevice/libdevice.10.bc`. A package is the root only where it holds
    `bin/ptxas`: CUDA 13's wheels share `nvidia/cu13`, so one of its other tools
    alone (nvdisasm, beside CUDA 12's nvcc) makes a package that is no toolkit.
    """
    # The plugin's own CUDA's package; with none selected, either.
    if cuda_major == 12:
      packages = ('nvidia.cuda_nvcc',)
    elif cuda_major == 13:
      packages = ('nvidia.cu13',)
    else:
      packages = ('nvidia.cu13', 'nvidia.cuda_nvcc')
    for name in packages:
      try:
        nvcc_module = importlib.import_module(name)
      except ImportError:
        continue
      file = getattr(nvcc_module, '__file__', None)
      if file is not None:
        paths = [pathlib.Path(file).parent]
      else:
        paths = [pathlib.Path(path) for path in getattr(nvcc_module, '__path__', None) or ()]
      for path in paths:
        if (path / 'bin' / 'ptxas').exists():
          return str(path)
    return None

  def _try_bazel_runfiles() -> str | None:
    """Try to get the path to the cuda installation in bazel runfiles."""
    python_runfiles = os.environ.get('PYTHON_RUNFILES')
    if not python_runfiles:
      return None
    for p in pathlib.Path(python_runfiles).glob('*cuda_nvcc*'):
      if p.is_dir() and (
          (p / 'bin' / 'ptxas').exists() or (p / 'bin' / 'nvdisasm').exists()
      ):
        return str(p)
    return None

  if (path := _try_cuda_root_environment_variable()) is not None:
    return path
  elif (path := _try_bazel_runfiles()) is not None:
    return path
  elif (path := _try_cuda_nvcc_import()) is not None:
    return path

  return None

# A root its user set before jax was imported, which no selection overrides.
_stated_mosaic_root = os.environ.get('MOSAIC_GPU_CUDA_ROOT')
# The CUDA toolkit XLA and Mosaic GPU use: the one its user set, else the
# selected CUDA plugin's (`select_cuda_toolkit`), else one for either CUDA.
cuda_path = _stated_mosaic_root or cuda_toolkit()


def select_cuda_toolkit(cuda_major: int) -> None:
  """Selects the toolkit of the CUDA plugin of `cuda_major` that registered as
  the CUDA backend, as it initializes (before any program lowers for it):
  XLA's (xla_gpu_cuda_data_dir), and Mosaic GPU's native helpers', its
  extension's and its plugin custom call's alike, which read it from
  MOSAIC_GPU_CUDA_ROOT, the one channel both share. A MOSAIC_GPU_CUDA_ROOT its
  user set stands for both."""
  global cuda_path
  if _stated_mosaic_root is not None:
    cuda_path = _stated_mosaic_root
    return
  cuda_path = cuda_toolkit(cuda_major)
  if cuda_path is not None:
    os.environ['MOSAIC_GPU_CUDA_ROOT'] = cuda_path
