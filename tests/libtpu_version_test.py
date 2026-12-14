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

import os
import types
from unittest import mock

from absl.testing import absltest
from jax._src import cloud_tpu_init
from jax._src import test_util as jtu
from jax._src import tpu_custom_call


def _libtpu(version):
  return types.SimpleNamespace(
      __version__=version, get_library_path=lambda: "/site/libtpu/libtpu.so")


class InstalledLibtpuVersionTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    environ = {k: v for k, v in os.environ.items() if k != "TPU_LIBRARY_PATH"}
    self.enter_context(mock.patch.dict(os.environ, environ, clear=True))
    self.enter_context(
        mock.patch.object(cloud_tpu_init, "running_in_cloud_tpu_vm", False))

  def test_an_installed_libtpu_is_read_off_a_cloud_tpu_vm(self):
    with mock.patch.object(
        cloud_tpu_init, "maybe_import_libtpu", return_value=_libtpu("0.0.53.1")):
      self.assertTrue(cloud_tpu_init.is_libtpu_at_least("0.0.55"))
      self.assertFalse(
          cloud_tpu_init.is_libtpu_at_least("0.0.55", off_vm=True))
      self.assertTrue(cloud_tpu_init.is_libtpu_at_least("0.0.53", off_vm=True))

  def test_no_installed_libtpu_reads_as_recent(self):
    with mock.patch.object(
        cloud_tpu_init, "maybe_import_libtpu", return_value=None):
      self.assertTrue(cloud_tpu_init.is_libtpu_at_least("0.0.55", off_vm=True))

  def test_another_library_reads_as_recent(self):
    with mock.patch.object(
        cloud_tpu_init, "maybe_import_libtpu", return_value=_libtpu("0.0.53")
    ), mock.patch.object(
        cloud_tpu_init, "get_tpu_library_path", return_value="/opt/libtpu.so"):
      self.assertTrue(cloud_tpu_init.is_libtpu_at_least("0.0.55", off_vm=True))

  def test_kernels_for_an_old_installed_libtpu_serialize_at_version_20(self):
    ctx = mock.Mock()
    ctx.is_forward_compat.return_value = False
    ctx.module_context.get_backend.return_value = object()
    with mock.patch.object(tpu_custom_call, "ir_version_override", None):
      for version, expected in (("0.0.53.1", 20), ("0.0.54", 20),
                                ("0.0.55", None)):
        with self.subTest(version), mock.patch.object(
            cloud_tpu_init, "maybe_import_libtpu",
            return_value=_libtpu(version)):
          self.assertEqual(tpu_custom_call.get_ir_version(ctx), expected)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
