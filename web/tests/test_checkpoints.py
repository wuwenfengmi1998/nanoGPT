import tempfile
import unittest
from pathlib import Path

from web.checkpoints import CheckpointStore, iter_checkpoint_paths


class CheckpointStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "data" / "out" / "out-test").mkdir(parents=True)
        (self.root / "data" / "out" / "out-test" / "ckpt.pt").write_bytes(b"not a real checkpoint")
        (self.root / "data" / "in" / "bad").mkdir(parents=True)
        (self.root / "data" / "in" / "bad" / "ckpt.pt").write_bytes(b"should not be scanned")
        (self.root / "runs").mkdir()
        self.store = CheckpointStore(self.root, self.root / "runs")

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_finds_checkpoint(self):
        paths = [path for path in iter_checkpoint_paths(self.root)]
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].parent.name, "out-test")
        self.assertEqual(paths[0].parent.parent.parent.name, "data")

    def test_resolve(self):
        path = self.store.resolve("data/out/out-test")
        self.assertEqual(path.name, "ckpt.pt")
        with self.assertRaises(ValueError):
            self.store.resolve("../out-test")
        with self.assertRaises(ValueError):
            self.store.resolve("/tmp/out-test")

    def test_delete(self):
        result = self.store.delete("data/out/out-test", [])
        self.assertGreaterEqual(result["freed_bytes"], 0)
        self.assertFalse((self.root / "data" / "out" / "out-test" / "ckpt.pt").exists())

    def test_delete_active_rejected(self):
        with self.assertRaises(ValueError):
            self.store.delete("data/out/out-test", ["data/out/out-test"])
        self.assertTrue((self.root / "data" / "out" / "out-test" / "ckpt.pt").exists())

    def test_scan_metadata_error_is_reported(self):
        items = self.store.scan([])
        self.assertEqual(len(items), 1)
        self.assertIsNotNone(items[0]["meta_error"])


if __name__ == "__main__":
    unittest.main()
