# Copyright 2024 The JAX Authors.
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

# Note: import <name> as <name> is required for names to be exported.
# See PEP 484 & https://github.com/jax-ml/jax/issues/7570

from jax._src.api import (
  clear_backends as clear_backends,
)
from jax._src.compiler import (
    get_compile_options as get_compile_options,
)
from jax._src.xla_bridge import (
  backends as backends,
  backend_xla_version as backend_xla_version,
  get_backend as get_backend,
  register_backend_factory as register_backend_factory,
)
from jax._src.interpreters.pxla import (
  clear_in_memory_compilation_cache as clear_in_memory_compilation_cache,
  get_default_device as get_default_device,
)
from jax._src import (
    util as _util
)
register_backend_cache = _util.register_cache

from jax._src.lib import (
    ifrt_proxy as ifrt_proxy
)

del _util


def no_contract_attribute(platform: str) -> str | None:
  """The frontend attribute (`jax.experimental.xla_metadata.set_xla_metadata`'s
  name) under which a float add, subtract or multiply rounds on its own, never
  contracted into a fused multiply-add, where the compiler of `platform` ("cpu",
  "cuda", "rocm", "tpu") honours it: XLA:CPU fences a marked operation, and
  XLA:GPU on CUDA contracts no float operation its emitters write (NVPTX fuses
  only an operation flagged to contract) while Mosaic GPU reads the mark. None
  for any other platform, whose compiler may contract a marked operation."""
  from jax._src import lib
  return lib.no_contract_attribute if platform in ("cpu", "cuda") else None
