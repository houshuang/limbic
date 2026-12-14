import unittest

from limbic.evidence import anchor, digest
from limbic.evidence import transcription as t


def correction(i, page, text, quote, replacement, nth=0):
    start = text.index(quote)
    for _ in range(nth):
        start = text.index(quote, start + 1)
    return dict(id=i, replacement=replacement, reason="scan", evidence="image",
                **anchor(page, text, start, start + len(quote)))


class Attestations(unittest.TestCase):
    def test_stale_on_text_or_image_change(self):
        a = t.attest("p1", "Øreholdt", level="human", by="ed", at="2026-12-14", image_sha256="img")
        self.assertEqual(a["text_sha256"], digest("Øreholdt".encode()))
        self.assertTrue(t.attested(a, "Øreholdt", "img"))
        self.assertFalse(t.attested(a, "Oreholdt", "img"))
        self.assertFalse(t.attested(a, "Øreholdt", "other"))
        self.assertEqual(t.status("p1", "Øreholdt", [a], "img"), "human")
        self.assertEqual(t.status("p1", "Oreholdt", [a], "img"), "stale")
        self.assertIsNone(t.status("p2", "Øreholdt", [a], "img"))
        with self.assertRaises(ValueError):
            t.attest("p1", "x", level="owner", by="ed", at="2026-12-14")

    def test_model_never_yields_human(self):
        m = t.attest("p1", "tekst", level="model", by="gpt", at="2026-12-14")
        self.assertEqual(t.status("p1", "tekst", [m]), "model")
        h = t.attest("p1", "tekst", level="human", by="ed", at="2026-12-15")
        self.assertEqual(t.status("p1", "tekst", [m, h]), "human")
        self.assertNotEqual(m["id"], h["id"])


class Overlay(unittest.TestCase):
    text = "Oreholdt gik hjem til Bergen og Oreholdt sov"

    def test_two_corrections_round_trip_and_shift_offsets(self):
        records = [dict(id="p1", text=self.text), dict(id="p2", text="urørt")]
        fixes = [correction("c2", "p1", self.text, "Oreholdt", "Øreholdt", nth=1),
                 correction("c1", "p1", self.text, "Oreholdt", "Ørreholdt")]
        out, ledger = t.apply_overlay(records, fixes)
        self.assertEqual(out[0]["text"], "Ørreholdt gik hjem til Bergen og Øreholdt sov")
        self.assertEqual(out[1], records[1])
        later = next(r for r in ledger if r["id"] == "c2")
        self.assertEqual((later["start"], later["output_start"]), (32, 33))
        self.assertEqual(out[0]["text"][later["output_start"]:later["output_end"]], "Øreholdt")
        self.assertEqual(later["output_sha256"], digest(out[0]["text"].encode()))
        self.assertEqual(t.revert_overlay(out, ledger), records)
        self.assertEqual(records[0]["text"], self.text)

    def test_overlapping_and_stale_spans_are_refused(self):
        records = [dict(id="p1", text=self.text)]
        with self.assertRaises(ValueError):
            t.apply_overlay(records, [correction("a", "p1", self.text, "Oreholdt gik", "x"),
                                      correction("b", "p1", self.text, "gik hjem", "y")])
        stale = correction("a", "p1", self.text + ".", "Oreholdt", "Øreholdt")
        with self.assertRaises(ValueError):
            t.apply_overlay(records, [stale])
        with self.assertRaises(ValueError):
            t.apply_overlay(records, [correction("a", "p9", self.text, "gik", "gikk")])

    def test_edited_output_does_not_revert(self):
        out, ledger = t.apply_overlay([dict(id="p1", text=self.text)],
                                      [correction("a", "p1", self.text, "Bergen", "Bjørgvin")])
        out[0]["text"] += "!"
        with self.assertRaises(ValueError):
            t.revert_overlay(out, ledger)


if __name__ == "__main__":
    unittest.main()
