"""End-to-end tests without network access or scientific data."""

import csv
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from preprocess.steinmetz_2019 import archive
from scripts.prepare_steinmetz import build, verify_session

NAME = "Cori_2016-12-14"


def make_release(root, bad_name=False):
    source = root / "original"
    source.mkdir()
    for key, data in {
        "spikes.times": [1.0, 0.3, 0.2, 2.0, 2.1, 1.1, 3.0],
        "spikes.clusters": [0, 1, 0, 0, 1, 1, 0],
        "clusters.peakChannel": [2, 1], "clusters.probes": [0, 1],
        "clusters.depths": [25, 50], "clusters._phy_annotation": [1, 2],
    }.items():
        np.save(source / (key + ".npy"), np.array(data)[:, None])
    labels = "ccf_ap\tccf_dv\tccf_lr\tallen_ontology\n1\t2\t3\tVISa\n10\t20\t30\tVISal\n"
    (source / "channels.brainLocation.tsv").write_text(labels)
    session = io.BytesIO()
    with tarfile.open(fileobj=session, mode="w") as inner:
        for p in source.iterdir():
            inner.add(p, arcname=p.name)
        if bad_name:
            inner.add(p, arcname="../escape")
    outer = io.BytesIO()
    with tarfile.open(fileobj=outer, mode="w") as tar:
        member = tarfile.TarInfo(NAME + ".tar")
        member.size = session.tell()
        session.seek(0)
        tar.addfile(member, session)
    path = root / archive.ARCHIVE
    with zipfile.ZipFile(path, mode="x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("allData.tar", outer.getvalue())
    return path


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_nested_release(self):
        src = make_release(self.root)
        with patch.object(archive, "N_BYTES", src.stat().st_size), \
                patch.object(archive, "MD5", archive.digest(src, "md5")):
            self.assertEqual(archive.fetch(self.root), src)
            raw = archive.extract(src, {NAME})
            self.assertEqual(raw, archive.extract(src, {NAME}))
        result = build(self.root, raw, [NAME], "fixture")
        manifest = json.loads((result / "manifest.json").read_text())
        self.assertEqual([manifest[k] for k in ("spikes", "clusters", "probes")], [6, 2, 2])
        with (result / "units.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r["brain_area"], r["phy_annotation"]) for r in rows],
                         [("VISal", "1"), ("VISa", "2")])
        with self.assertRaisesRegex(ValueError, "overwrite"):
            build(self.root, raw, [NAME], "fixture")
        # Alter one source label. Validation must not silently accept the old HDF5s.
        tsv = raw / NAME / "channels.brainLocation.tsv"
        tsv.write_text(tsv.read_text().replace("VISal", "VISp"))
        with self.assertRaises(AssertionError):
            verify_session(raw / NAME, next((result / "steinmetz_2019").glob("*.h5")),
                           sorted((result / "steinmetz_2019_probes").glob("*.h5")), None)

    def test_no_unsafe_tar_member(self):
        with self.assertRaisesRegex(ValueError, "Unexpected ALF"):
            archive.extract(make_release(self.root, bad_name=True), {NAME})
        self.assertFalse((self.root / "sessions").exists())

    def test_reject_modified_archive(self):
        src = make_release(self.root)
        with patch.object(archive, "N_BYTES", src.stat().st_size):
            with self.assertRaisesRegex(ValueError, "MD5"):
                archive.fetch(self.root)
