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

"""Declares target-platform prebuilt @rime_xla header and shared library repos from AshishKumar4/rime."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

_RIME_VERSION = "0.2.18"

_RIME_XLA_ARCHIVES = (
    (
        "rime_xla_linux_x86_64",
        "x86_64-unknown-linux-gnu",
        "sha256-B8fRwN31T7zrsnhCm3+COo0ikAQSUgpm8XQFO/Z+SS0=",
    ),
    (
        "rime_xla_linux_aarch64",
        "aarch64-unknown-linux-gnu",
        "sha256-Je+Lf/mHEyNruBsNa3e9s23AEiuFN178TQrD8D8toQk=",
    ),
    (
        "rime_xla_macos_aarch64",
        "aarch64-apple-darwin",
        "sha256-rs2wrTPqkVpiH8eTTjzOYFkioSlb5ZFrxxwq+Vivubc=",
    ),
)

def _rime_xla_ext_impl(mctx):
    for repo_name, triple, integrity in _RIME_XLA_ARCHIVES:
        stem = "rime_xla-%s-%s" % (_RIME_VERSION, triple)
        http_archive(
            name = repo_name,
            urls = [
                "https://github.com/AshishKumar4/rime/releases/download/v%s/%s.tar.gz" % (_RIME_VERSION, stem),
            ],
            integrity = integrity,
            strip_prefix = stem,
        )
    return mctx.extension_metadata(reproducible = True)

rime_xla_ext = module_extension(implementation = _rime_xla_ext_impl)
