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

from absl.testing import absltest

from jax._src import test_util as jtu


def _field(number: int, wire: int, payload: bytes) -> bytes:
  return _varint(number << 3 | wire) + payload


def _varint(value: int) -> bytes:
  out = bytearray()
  while True:
    byte, value = value & 0x7F, value >> 7
    out.append(byte | (0x80 if value else 0))
    if not value:
      return bytes(out)


def _bytes(number: int, value: bytes) -> bytes:
  return _field(number, 2, _varint(len(value)) + value)


class MosaicGpuRecordsTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    try:
      from jax.extend import mosaic_gpu
      mosaic_gpu.kernel_record(b"")
    except ModuleNotFoundError:
      self.skipTest("no Mosaic GPU extension in this jaxlib")
    self.mosaic_gpu = mosaic_gpu

  def test_a_kernel_record_reads_every_field_the_writer_sets(self):
    # A record as the plugin writes one (protobuf's wire format), every fact
    # the reader names set.
    note = _bytes(1, b"spill") + _bytes(2, b"8 bytes spill stores")
    record = (_field(1, 0, _varint(4)) + _bytes(8, b"\x7fELF")
              + _bytes(9, b"kernel") + _field(10, 0, _varint(1024))
              + _field(11, 0, _varint(2)) + _field(100, 0, _varint(8))
              + _bytes(102, note) + _field(103, 0, _varint(16384))
              + _field(104, 0, _varint(40)) + _field(105, 0, _varint(0)))
    read = self.mosaic_gpu.kernel_record(record)
    self.assertEqual(read, {
        "kernel_name": "kernel", "gpu_binary": b"\x7fELF", "smem_bytes": 1024,
        "cluster_size": 2, "spilled_bytes": 8,
        "assembler_notes": [("spill", "8 bytes spill stores")],
        "smem_scratch_bytes": 16384, "tmem_scratch_cols": 40,
        "tmem_collective_scratch_cols": 0})

  def test_a_fact_the_record_does_not_hold_reads_as_none(self):
    # A kernel no Pallas lowering estimated, assembled where no spill was
    # measured: its optional facts are none, not zero.
    read = self.mosaic_gpu.kernel_record(
        _bytes(8, b"\x7fELF") + _bytes(9, b"kernel"))
    self.assertEqual(
        {name: read[name] for name in (
            "spilled_bytes", "smem_scratch_bytes", "tmem_scratch_cols",
            "tmem_collective_scratch_cols")},
        dict.fromkeys((
            "spilled_bytes", "smem_scratch_bytes", "tmem_scratch_cols",
            "tmem_collective_scratch_cols"))
    )

  def test_bytes_that_are_no_kernel_record_read_as_none(self):
    # An unknown field, no binary, or bytes that do not parse.
    self.assertIsNone(self.mosaic_gpu.kernel_record(
        _bytes(8, b"\x7fELF") + _bytes(9, b"k") + _bytes(200, b"x")))
    self.assertIsNone(self.mosaic_gpu.kernel_record(_bytes(9, b"k")))
    self.assertIsNone(self.mosaic_gpu.kernel_record(b"\xff\xff\xff"))


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
