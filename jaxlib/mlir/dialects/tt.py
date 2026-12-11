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

"""The Triton dialect's operations under jaxlib's own dialect search prefix.

MLIR finds a dialect's operation classes by importing `<prefix>.<namespace>`
under each dialect search prefix and keeps the module it finds; the Triton
dialect's namespace is `tt`, so it is found here, its first lookup kept."""

from jaxlib.triton.dialect import *  # noqa: F401,F403
