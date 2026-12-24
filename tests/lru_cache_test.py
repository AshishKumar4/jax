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

from __future__ import annotations

import errno
import importlib.util
import os
import tempfile
import threading
import time
from unittest import mock

from absl.testing import absltest

from jax._src import path as pathlib
from jax._src.lru_cache import _ATIME_SUFFIX, _CACHE_SUFFIX, LRUCache
import jax._src.test_util as jtu


class LRUCacheTestCase(jtu.JaxTestCase):
  name: str | None
  path: pathlib.Path | None

  def setUp(self):
    if importlib.util.find_spec("filelock") is None:
      self.skipTest("filelock is not installed")

    super().setUp()
    tmpdir = tempfile.TemporaryDirectory()
    self.enter_context(tmpdir)
    self.name = tmpdir.name
    self.path = pathlib.Path(self.name)

  def tearDown(self):
    self.path = None
    self.name = None
    super().tearDown()

  def assertCacheKeys(self, keys):
    self.assertEqual(set(self.path.glob(f"*{_CACHE_SUFFIX}")), {self.path / f"{key}{_CACHE_SUFFIX}" for key in keys})


class LRUCacheTest(LRUCacheTestCase):

  def test_get_nonexistent_key(self):
    cache = LRUCache(self.name, max_size=-1)
    self.assertIsNone(cache.get("a"))

  def test_put_and_get_key(self):
    cache = LRUCache(self.name, max_size=-1)

    cache.put("a", b"a")
    self.assertEqual(cache.get("a"), b"a")
    self.assertCacheKeys(("a",))

    cache.put("b", b"b")
    self.assertEqual(cache.get("a"), b"a")
    self.assertEqual(cache.get("b"), b"b")
    self.assertCacheKeys(("a", "b"))

  def test_put_empty_value(self):
    cache = LRUCache(self.name, max_size=-1)

    cache.put("a", b"")
    self.assertEqual(cache.get("a"), b"")

  def test_put_empty_key(self):
    cache = LRUCache(self.name, max_size=-1)

    with self.assertRaisesRegex(ValueError, r"key cannot be empty"):
      cache.put("", b"a")

  def test_delete(self):
    cache = LRUCache(self.name, max_size=-1)

    cache.put("a", b"a")
    cache.put("b", b"b")
    cache.delete("a")
    self.assertIsNone(cache.get("a"))
    self.assertEqual(cache.get("b"), b"b")
    self.assertCacheKeys(("b",))

    # A key with no entry is not an error, and a put after a delete stores.
    cache.delete("a")
    cache.put("a", b"a2")
    self.assertEqual(cache.get("a"), b"a2")

  def test_delete_removes_the_atime_of_the_entry(self):
    cache = LRUCache(self.name, max_size=1000)

    cache.put("a", b"a")
    cache.put("b", b"b")
    self.assertEqual(cache.get("a"), b"a")
    self.assertTrue((self.path / f"a{_ATIME_SUFFIX}").exists())
    cache.delete("a")
    self.assertIsNone(cache.get("a"))
    self.assertFalse((self.path / f"a{_ATIME_SUFFIX}").exists())
    self.assertCacheKeys(("b",))

  def test_delete_empty_key(self):
    cache = LRUCache(self.name, max_size=-1)

    with self.assertRaisesRegex(ValueError, r"key cannot be empty"):
      cache.delete("")

  def test_eviction(self):
    cache = LRUCache(self.name, max_size=2)

    cache.put("a", b"a")
    cache.put("b", b"b")

    # `sleep()` is necessary to guarantee that `b`'s timestamp is strictly greater than `a`'s
    time.sleep(1)
    cache.get("b")

    # write `c`. `a` should be evicted
    cache.put("c", b"c")
    self.assertCacheKeys(("b", "c"))

    # calling `get()` on `b` makes `c` least recently used
    time.sleep(1)
    cache.get("b")

    # write `d`. `c` should be evicted
    cache.put("d", b"d")
    self.assertCacheKeys(("b", "d"))

  def test_eviction_with_empty_value(self):
    cache = LRUCache(self.name, max_size=1)

    cache.put("a", b"a")

    # write `b` with length 0
    # eviction should not happen even though the cache is full
    cache.put("b", b"")
    self.assertCacheKeys(("a", "b"))

    # calling `get()` on `a` makes `b` least recently used
    time.sleep(1)
    cache.get("a")

    # writing `c` should result in evicting the
    # least recent used file (`b`) first,
    # but this is not sufficient to make room for `c`,
    # so `a` should be evicted as well
    cache.put("c", b"c")
    self.assertCacheKeys(("c",))

  def test_existing_cache_dir(self):
    cache = LRUCache(self.name, max_size=2)

    cache.put("a", b"a")

    # simulates reinitializing the cache in another process
    del cache
    cache = LRUCache(self.name, max_size=2)

    self.assertEqual(cache.get("a"), b"a")

    # ensure that the LRU policy survives cache reinitialization
    cache.put("b", b"b")

    # calling `get()` on `a` makes `b` least recently used
    time.sleep(1)
    cache.get("a")

    # write `c`. `b` should be evicted
    cache.put("c", b"c")
    self.assertCacheKeys(("a", "c"))

  def test_missing_atime_is_evicted_first(self):
    cache = LRUCache(self.name, max_size=2)

    cache.put("a", b"a")
    (self.path / f"a{_ATIME_SUFFIX}").unlink()

    # A missing atime should not prevent writes while there is enough space.
    cache.put("b", b"b")
    self.assertCacheKeys(("a", "b"))

    # Once eviction is needed, the entry without an atime should be evicted
    # before entries with a valid atime.
    cache.put("c", b"c")
    self.assertCacheKeys(("b", "c"))

  def test_enable_eviction_for_existing_unbounded_cache(self):
    cache = LRUCache(self.name, max_size=-1)
    cache.put("a", b"a")

    # Unbounded caches intentionally do not have atime files. Enabling
    # eviction for an existing cache directory should preserve those entries
    # while there is enough space and should not prevent new writes.
    cache = LRUCache(self.name, max_size=2)
    cache.put("b", b"b")
    self.assertCacheKeys(("a", "b"))

  def test_replace(self):
    for max_size in (-1, 4):
      cache = LRUCache(self.name, max_size=max_size)
      cache.replace("a", b"aa")
      cache.put("b", b"b")
      cache.replace("a", b"ccc")
      self.assertEqual((cache.get("a"), cache.get("b")), (b"ccc", b"b"))
      self.assertCacheKeys(("a", "b"))
      cache.delete("a")
      cache.delete("b")

    # One larger than the cache leaves the one it was to replace.
    cache.put("a", b"aa")
    with self.assertWarns(UserWarning):
      cache.replace("a", b"ccccc")
    self.assertEqual(cache.get("a"), b"aa")

  def test_a_write_that_fails_leaves_every_entry(self):
    # Of a cache with room for one of the two alone.
    cache = LRUCache(self.name, max_size=3)
    cache.put("a", b"aa")

    def full(opened, _):
      if isinstance(opened, int):
        os.close(opened)
      raise OSError(errno.ENOSPC, "no space left on device")

    # As it is written aside, and as it is published.
    for write, key, published in ((cache.put, "b", "link"), (cache.replace, "b", "replace"),
                                  (cache.replace, "a", "replace")):
      for failing in ("fdopen", published):
        with mock.patch.object(os, failing, side_effect=full), self.assertRaises(OSError):
          write(key, b"bb")
        self.assertEqual(cache.get("a"), b"aa")
        self.assertCacheKeys(("a",))
    self.assertEmpty(list(self.path.glob("*.tmp")))
    cache.put("b", b"bb")
    self.assertCacheKeys(("b",))

  def test_max_size(self):
    cache = LRUCache(self.name, max_size=1)

    msg = (r"Cache value for key .+? of size \d+ bytes exceeds the maximum "
           r"cache size of \d+ bytes")
    with self.assertWarnsRegex(UserWarning, msg):
      cache.put("a", b"aaaa")
    self.assertIsNone(cache.get("a"))
    self.assertEqual(set(self.path.glob(f"*{_CACHE_SUFFIX}")), set())

  # Check that we don't write access time file when the eviction policy is
  # disabled. Writing this file can be extremely unperformant and cause
  # problems on large-scale network storage.
  def test_a_reader_beside_a_writer_sees_a_whole_entry_or_none(self):
    # Readers of an unbounded cache take no lock: an entry another process is
    # writing must never be read in part.
    cache = LRUCache(self.name, max_size=-1)
    value = bytes(range(256)) * (1 << 17)
    seen = []
    for index in range(16):
      key = f"entry{index}"
      writer = threading.Thread(target=cache.put, args=(key, value))
      writer.start()
      while writer.is_alive():
        if (read := cache.get(key)) is not None:
          seen.append(len(read))
      writer.join()
    self.assertEqual(set(seen) - {len(value)}, set())
    self.assertEmpty([path for path in self.path.iterdir() if not path.name.endswith(_CACHE_SUFFIX)])

  def test_concurrent_put_does_not_replace_the_first_complete_entry(self):
    late = LRUCache(self.name, max_size=-1)
    winner = LRUCache(self.name, max_size=-1)
    observed_miss = threading.Event()
    resume = threading.Event()

    link = os.link

    def pause_after_miss(source, target):
      if threading.current_thread() is writer:
        observed_miss.set()
        if not resume.wait(10):
          raise RuntimeError("writer not released")
      link(source, target)

    with mock.patch.object(os, "link", side_effect=pause_after_miss):
      writer = threading.Thread(target=late.put, args=("same-key", b"late payload"))
      writer.start()
      try:
        self.assertTrue(observed_miss.wait(10))
        winner.put("same-key", b"first complete payload")
        self.assertEqual(winner.get("same-key"), b"first complete payload")
      finally:
        resume.set()
        writer.join(10)
    self.assertFalse(writer.is_alive())
    self.assertEqual(late.get("same-key"), b"first complete payload")
    self.assertEqual(list(self.path.iterdir()), [self.path / f"same-key{_CACHE_SUFFIX}"])


  def test_an_entry_written_aside_takes_the_umask_s_permissions(self):
    # Written as `write_bytes` writes, so another trusted user of a shared
    # cache directory reads it where the umask lets them.
    cache = LRUCache(self.name, max_size=-1)
    previous = os.umask(0o022)
    try:
      cache.put("shared", b"value")
    finally:
      os.umask(previous)
    mode = os.stat(self.path / f"shared{_CACHE_SUFFIX}").st_mode & 0o777
    self.assertEqual(mode, 0o644)

  def test_a_key_as_long_as_its_entry_s_name_allows_is_written(self):
    # The temporary name is short, whatever the key: a key whose entry's name
    # is as long as the filesystem allows is still written.
    cache = LRUCache(self.name, max_size=-1)
    limit = os.pathconf(self.path, "PC_NAME_MAX")
    key = "k" * (limit - len(_CACHE_SUFFIX))
    cache.put(key, b"value")
    self.assertEqual(cache.get(key), b"value")

  def test_no_atime_file(self):
    cache = LRUCache(self.name, max_size=-1)

    cache.put("a", b"a")
    self.assertEmpty(list(self.path.glob(f"*{_ATIME_SUFFIX}")))

    cache.get("a")
    self.assertEmpty(list(self.path.glob(f"*{_ATIME_SUFFIX}")))


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
