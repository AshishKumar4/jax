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
"""A runtime error's payloads are read with the schema jaxlib states."""

from absl.testing import absltest
from jax._src import test_util as jtu
from jax._src.lib import _jax

try:  # A reader's dependency, not jax's.
  from google.protobuf import descriptor_pb2
  from google.protobuf import descriptor_pool
  from google.protobuf import message_factory
except ImportError:
  descriptor_pb2 = None


def _message_classes() -> dict[str, type]:
  """Each payload key's message class, built from jaxlib's stated schema."""
  file = descriptor_pb2.FileDescriptorProto.FromString(
      _jax.error_payloads_descriptor())
  pool = descriptor_pool.DescriptorPool()
  pool.Add(file)
  return {key: message_factory.GetMessageClass(pool.FindMessageTypeByName(name))
          for key, name in _jax.error_payload_messages.items()}


class ErrorPayloadsTest(jtu.JaxTestCase):

  def setUp(self):
    if descriptor_pb2 is None:
      self.skipTest("reading the schema takes the protobuf package")
    super().setUp()

  def test_each_payload_key_names_a_message_of_the_stated_schema(self):
    classes = _message_classes()
    self.assertIn("tf-allocator-allocation-error", classes)
    self.assertEqual(
        {c.DESCRIPTOR.name for c in classes.values()},
        {"MemoryAllocationFailure", "AutotuneExhausted", "RedzoneCheckFailure",
         "KernelResourceExceeded", "KernelLaunchFailure"})


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
