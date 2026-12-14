import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1]/"skills/smart-ocr/scripts/export_pages.py"
spec = importlib.util.spec_from_file_location("export_pages", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Export(unittest.TestCase):
    def test_mismatch_and_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"a.txt").write_text("visible")
            (root/"a.json").write_text(json.dumps(dict(image_sha256="ab"*32, route="vote")))
            inv = dict(id="x", pages=[dict(scan=1, stem="a", image_sha256="ab"*32), dict(scan=2)])
            rows = list(mod.export(inv, root))
            self.assertTrue(rows[0]["transcribed"])
            self.assertIn("failure", rows[1])
            inv["pages"][0]["image_sha256"] = "bad"
            with self.assertRaises(ValueError):
                list(mod.export(inv, root))
