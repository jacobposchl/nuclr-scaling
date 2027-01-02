"""Linux filesystem tests. Use a synthetic reader when scientific libraries are absent."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.artifacts import collection_dedup as dd
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json


class MetadataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / "artifacts"
        self.store = ArtifactStore(self.root)
        self.names = []
        self.manifests = {}
        for i in range(3):
            recipe = {"checkpoint_id": str(i) * 64}
            version = self.store.identity("collections", recipe)
            base = self.store.path("collections", version)
            shard = base / "session-00000"
            shard.mkdir(parents=True)
            write_json(shard / "units.json", [{"unit_uid": "sample"}])
            write_json(shard / "windows.json", [{"start": 0, "end": 1}])
            for path in shard.iterdir():
                path.chmod([0o644, 0o664, 0o444][i])
                os.utime(path, ns=(100 + i, 100 + i))
            (shard / "embeddings.h5").write_bytes(b"identical non-target data")
            write_json(base / "index.json", {"sessions": [{"shard": shard.name}]})
            payloads = {str(p.relative_to(base)): file_digest(p)
                        for p in base.rglob("*") if p.is_file()}
            write_json(base / "manifest.json", dict(id=version, kind="collections",
                       schema_version=1, recipe=recipe, parents=[], files=payloads))
            self.manifests[version] = file_digest(base / "manifest.json")
            self.names.append(shard)
        self.version = self.names[0].parent.name
        self.initial = digest(self.manifests)
        self.reader = patch.object(dd, "reader", return_value={"version": self.version})
        self.reader.start()
        self.addCleanup(self.reader.stop)

    def job(self, mode="check", plan=None, state=None, protect=True):
        self.output = Path(tempfile.mkdtemp(dir=self.home))
        return dd.run(self.root, self.output, mode, self.initial, self.version,
                      protect=protect and mode != "verify", plan_sha256=plan, state_sha256=state)

    def units(self):
        return [p / "units.json" for p in self.names]

    def apply(self):
        checked = self.job()
        return self.job("apply", plan=checked["plan_sha256"])

    def test_protected_publication_and_independent_verification(self):
        before = dd.scan(self.root)
        checked = self.job()
        self.assertEqual(before, dd.scan(self.root))
        plan = gzip.decompress((self.output / "plan.json.gz").read_bytes())
        self.assertEqual(hashlib.sha256(plan).hexdigest(), checked["plan_sha256"])
        self.assertEqual(checked["links"], 4)
        self.assertEqual(checked["mtime_changes"], 4)
        self.assertEqual(checked["protected"], 4)
        actual = self.job("apply", plan=checked["plan_sha256"])
        self.assertEqual(actual["applied"], 6)
        self.assertEqual(actual["shared_inodes"], 2)
        self.assertEqual(len(gzip.decompress((self.output / "outcomes.jsonl.gz").read_bytes()).splitlines()), 6)
        proof = dd.verify_state(self.root, actual["state_sha256"])
        self.assertEqual(len(proof), 6)
        for path in self.units():
            self.assertTrue(path.samefile(self.units()[0]))
            self.assertEqual(path.stat().st_mtime_ns, 100)
            self.assertEqual(path.stat().st_mode & 0o777, 0o444)
            self.assertEqual(path.stat().st_nlink, 3)
            self.assertEqual(proof[str(path.relative_to(self.root))][2], path.stat().st_ino)
        for v in self.manifests:
            self.store.read("collections", v)
        verified = self.job("verify", state=actual["state_sha256"])
        self.assertEqual(verified["shared_paths"], 6)
        self.assertFalse((self.root / ".working").exists())
        self.assertEqual(self.job()["links"], 0)
        with self.assertRaisesRegex(ValueError, "Plan changed"):
            self.job("apply", plan=checked["plan_sha256"])
        os.link(self.units()[0], self.home / "other")
        with self.assertRaisesRegex(ValueError, "state"):
            dd.verify_state(self.root, actual["state_sha256"])

    def test_modes_external_links_and_xattrs(self):
        self.assertEqual(self.job(protect=False)["links"], 0)
        first, second, third = self.units()
        for path in (first, second):
            path.chmod(0o600)
        ext = self.home / "unrelated"
        os.link(third, ext)
        os.setxattr(self.names[0] / "windows.json", "user.marker", b"original")
        report = self.apply()
        self.assertEqual(report["skipped"], {"already_linked": 1, "extended_attributes": 1})
        self.assertEqual(report["links"], 2)
        self.assertEqual(first.stat().st_mode & 0o777, 0o400)
        self.assertTrue(first.samefile(second))
        self.assertTrue(third.samefile(ext))
        self.assertFalse(third.samefile(first))
        self.assertEqual(os.getxattr(self.names[0] / "windows.json", "user.marker"), b"original")

    def test_separate_read_access_and_file_types(self):
        self.units()[0].chmod(0o600)
        self.assertEqual(self.apply()["links"], 3)
        self.assertFalse(self.units()[0].samefile(self.units()[1]))
        self.assertEqual(self.units()[0].stat().st_mode & 0o777, 0o600)
        paths = [p / "embeddings.h5" for p in self.names]
        self.assertEqual(len({p.stat().st_ino for p in paths}), 3)

    def test_drift_before_apply(self):
        plan = self.job()["plan_sha256"]
        os.utime(self.units()[1], ns=(1, 2))
        with self.assertRaisesRegex(ValueError, "Plan changed"):
            self.job("apply", plan=plan)
        self.assertEqual(len({p.stat().st_ino for p in self.units()}), 3)

    def test_invalid_manifest_and_non_target_bytes(self):
        self.initial = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest set"):
            self.job()
        self.initial = digest(self.manifests)
        (self.names[0] / "embeddings.h5").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "payload hash"):
            self.job()

    def test_refuse_symlink(self):
        path = self.units()[0]
        other = self.home / "external"
        path.rename(other)
        path.symlink_to(other)
        with self.assertRaises(OSError):
            self.job()
        self.assertTrue(path.is_symlink())

    def test_open_writer_and_concurrent_lock(self):
        (self.names[-1] / "windows.json").chmod(0o644)
        plan = self.job()
        before = dd.scan(self.root)
        with (self.names[-1] / "windows.json").open("r+b"):
            with self.assertRaises(BlockingIOError):
                self.job("apply", plan=plan["plan_sha256"])
        self.assertEqual(before, dd.scan(self.root))
        with dd._opened(self.root, dd.DIR) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.job()
        self.assertEqual(len({p.stat().st_ino for p in self.units()}), 3)

    def test_interrupted_staging(self):
        before = dd.scan(self.root)
        with patch.object(os, "fchmod", side_effect=OSError("staging failure")):
            with self.assertRaisesRegex(OSError, "staging failure"):
                self.apply()
        self.assertEqual(before, dd.scan(self.root))
        self.assertFalse(list(self.root.rglob(".nuclr-*")))

    def test_mid_batch_interruption(self):
        original = dd._exchange
        called = []

        def fail_after_one(*args):
            if called:
                raise RuntimeError("interrupt")
            called.append(True)
            return original(*args)

        with patch.object(dd, "_exchange", side_effect=fail_after_one):
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                self.apply()
        self.assertFalse(list(self.root.rglob(".nuclr-*")))
        self.assertFalse((self.output / "summary.json").exists())
        self.assertTrue((self.output / "plan.json.gz").exists())
        self.assertEqual(len(gzip.decompress((self.output / "outcomes.jsonl.gz").read_bytes()).splitlines()), 1)
        for v in self.manifests:
            self.store.read("collections", v)

    def test_foreign_inode_substituted_at_exchange(self):
        original = dd._exchange
        foreign = self.home / "foreign"
        foreign.write_bytes(b"unrelated")
        called = []

        def replace_once(folder, name, temp):
            if not called:
                called.append(True)
                os.replace(foreign, name, dst_dir_fd=folder)
            return original(folder, name, temp)

        with patch.object(dd, "_exchange", side_effect=replace_once):
            with self.assertRaises(ValueError):
                self.apply()
        self.assertFalse(list(self.root.rglob(".nuclr-*")))
        self.assertTrue(any(p.read_bytes() == b"unrelated" for p in self.root.rglob("*.json")))

    def test_invalid_metadata(self):
        with self.assertRaises(UnicodeDecodeError):
            dd._metadata("units.json", b"\xff")
        with self.assertRaises(ValueError):
            dd._metadata("windows.json", b'[{"start":2,"end":1}]')


if __name__ == "__main__":
    unittest.main()
