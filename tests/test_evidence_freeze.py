import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from limbic.evidence import digest
from limbic.evidence import freeze as fz


class Freeze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "src"
        (self.root / "vol").mkdir(parents=True)
        (self.root / "vol" / "pages.jsonl").write_text("one\n")
        (self.root / "vol" / "scan.txt").write_text("abc")
        (self.root / "notes.tmp").write_text("scratch")
        os.symlink("vol/scan.txt", self.root / "current")

    def tearDown(self):
        self.tmp.cleanup()

    def test_manifest_and_clean_check(self):
        m = fz.freeze(self.root, exclude=("*.tmp",))
        files = {f["path"]: f for f in m["files"]}
        self.assertEqual(sorted(files), ["current", "vol/pages.jsonl", "vol/scan.txt"])
        self.assertEqual(files["vol/scan.txt"], dict(path="vol/scan.txt", bytes=3, sha256=digest(b"abc")))
        self.assertEqual(files["current"]["symlink_target"], "vol/scan.txt")
        self.assertEqual(m["counts"], {"**/*": 3})
        self.assertEqual(fz.check(m, self.root), [])
        (self.root / "other.tmp").write_text("excluded")
        self.assertEqual(fz.check(m, self.root), [])

    def test_added_removed_changed_and_retargeted(self):
        m = fz.freeze(self.root, include=("vol/*", "current"))
        (self.root / "vol" / "new.txt").write_text("x")
        (self.root / "vol" / "pages.jsonl").unlink()
        (self.root / "vol" / "scan.txt").write_text("abd")
        (self.root / "vol" / "other.txt").write_text("abd")
        os.remove(self.root / "current")
        os.symlink("vol/other.txt", self.root / "current")
        self.assertEqual(fz.check(m, self.root), [
            "retargeted current: vol/scan.txt -> vol/other.txt",
            "added vol/new.txt", "added vol/other.txt", "removed vol/pages.jsonl",
            "changed vol/scan.txt: sha256"])
        (self.root / "vol" / "scan.txt").write_text("abcd")
        self.assertIn("changed vol/scan.txt: 3 -> 4 bytes", fz.check(m, self.root))

    def test_sources_must_match_the_manifest(self):
        m = fz.freeze(self.root)
        book = {"sources": [dict(id="vol", path="vol/pages.jsonl", parent_hash=digest(b"one\n")),
                            dict(id="old", path="vol/pages.jsonl", parent_hash=digest(b"zero\n")),
                            dict(id="gone", path="vol/missing.jsonl", parent_hash="x"),
                            dict(id="web")]}
        self.assertEqual(fz.check_sources(book, m), [
            "source old: parent_hash differs from the manifest",
            "source gone: vol/missing.jsonl is not frozen"])

    def test_command_writes_and_checks(self):
        manifest = Path(self.tmp.name) / "freeze.json"
        run = lambda *a: subprocess.run([sys.executable, "-m", "limbic.evidence", "freeze", *a,
                                         str(manifest), "--root", str(self.root)], capture_output=True, text=True)
        self.assertEqual(run("write").returncode, 0)
        self.assertEqual(len(json.loads(manifest.read_text())["files"]), 4)
        self.assertEqual(run("check").returncode, 0)
        (self.root / "vol" / "scan.txt").write_text("abd")
        out = run("check")
        self.assertEqual((out.returncode, out.stdout.strip()), (1, "changed current: sha256\nchanged vol/scan.txt: sha256"))


if __name__ == "__main__":
    unittest.main()
