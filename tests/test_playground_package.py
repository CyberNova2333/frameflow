# SPDX-License-Identifier: AGPL-3.0-only
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_playground import read_lock, unpack_model, digest, MODEL_FILES

class PlaygroundPackageTests(unittest.TestCase):
    def test_lock(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(len(read_lock(root / "playground/models.lock.json")), 4)
    def fixture(self, directory, extra=None, omit=None):
        path = directory / "model.tar.gz"
        values = dict.fromkeys(MODEL_FILES, b"notice")
        values.update({"graph.json": b'{"ops":[]}', "model.json": json.dumps({"meta":{"model":"GameFI-Lite","format_version":1,"n_params":2}}).encode(), "model.bin": bytes(4), "DATA_PROVENANCE.json": b'{}'})
        if omit: values.pop(omit)
        with tarfile.open(path, "w:gz") as tf:
            for name, raw in values.items():
                member = tarfile.TarInfo("gamefi-lite/" + name); member.size = len(raw)
                tf.addfile(member, io.BytesIO(raw))
            if extra:
                member = tarfile.TarInfo(extra); member.size = 1
                tf.addfile(member, io.BytesIO(b"x"))
        entry={"id":"gamefi-lite","label":"GameFI-Lite","task":"interp","size":path.stat().st_size,"sha256":digest(path)}
        return path,entry
    def test_verified_assembly(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);archive,e=self.fixture(d)
            info=unpack_model(archive,e,d/"out")
            self.assertEqual(info["parameters"],2)
            self.assertTrue((d/"out/LICENSE.txt").is_file())
            self.assertTrue((d/"out/DATA_PROVENANCE.json").is_file())
    def test_reject_unexpected_path_or_missing_notice(self):
        for extra,omit in [("gamefi-lite/../escape",None),("gamefi-lite/model.bin",None),(None,"LICENSE")]:
            with self.subTest(extra=extra,omit=omit),tempfile.TemporaryDirectory() as td:
                d=Path(td);archive,e=self.fixture(d,extra,omit)
                with self.assertRaises(ValueError):unpack_model(archive,e,d/"out")
                self.assertFalse((d/"out").exists())
    def test_reject_digest(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);archive,e=self.fixture(d);e["sha256"]="0"*64
            with self.assertRaises(ValueError):unpack_model(archive,e,d/"out")
