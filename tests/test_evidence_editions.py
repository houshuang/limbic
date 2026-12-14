import unittest

from limbic.evidence import anchor, locate, page_record, validate, verify
from limbic.evidence import editions


class Locate(unittest.TestCase):
    def test_whitespace_tolerant_and_unique(self):
        text = "Han gik\n  hjem. Og han gik ud."
        start, end = locate(text, "gik hjem.")
        self.assertEqual(text[start:end], "gik\n  hjem.")
        for phrase in ("gik", "borte", "  "):
            with self.assertRaises(ValueError):
                locate(text, phrase)
        self.assertEqual(locate(text, "Han gik"), (0, 7))


class Segment(unittest.TestCase):
    texts = {"p1": "Title\nFirst scene begins", "p2": "and goes on. Second scene here",
             "p3": "and closes at the end. Notes"}

    def test_segments_run_across_pages(self):
        segs = editions.segment(self.texts, ["p1", "p2", "p3"],
                                [("p1", "First scene"), ("p2", "Second scene")], ("p3", "the end."))
        self.assertEqual([[a["page"] for a in s] for s in segs], [["p1", "p2"], ["p2", "p3"]])
        self.assertEqual(segs[0][0]["quote"], "First scene begins")
        self.assertEqual(segs[0][1]["quote"], "and goes on. ")
        self.assertEqual(segs[1][1]["quote"], "and closes at the end.")
        self.assertTrue(all(verify(a, self.texts[a["page"]]) for s in segs for a in s))
        whole = editions.segment(self.texts, ["p1", "p2", "p3"], [("p2", "Second")], ("p3", None))
        self.assertEqual(whole[0][1]["quote"], self.texts["p3"])

    def test_repeated_or_backward_boundaries_raise(self):
        with self.assertRaises(ValueError):
            editions.segment(self.texts, ["p1", "p2", "p3"], [("p2", "on")], ("p3", None))
        with self.assertRaises(ValueError):
            editions.segment(self.texts, ["p1", "p2", "p3"], [("p3", "Notes")], ("p2", "goes on."))


def book():
    left, right = "To be or not to be", "Being or not being"
    pages = [page_record("a", 1, text=left), page_record("b", 1, text=right)]
    return dict(format=1,
                sources=[dict(id=s, family=s, work="Play", uri="urn:" + s, edition=s, access="private")
                         for s in ("a", "b")],
                pages=pages, passages=[dict(id="p")],
                anchors=[dict(id="la", **anchor("a:1", left, 0, 5)), dict(id="ra", **anchor("b:1", right, 0, 5))],
                units=[dict(id="u1", witness="a", seq=1, kind="line", text=left, page="a:1"),
                       dict(id="u2", witness="b", seq=1, kind="line", text=right, page="b:1")],
                claims=[], relations=[],
                alignments=[dict(id="l1", passage="p", left=["la"], right=["ra"], kind="parallel",
                                 status="candidate", anchors=["la", "ra"]),
                            dict(id="l2", passage="p", left=["u1"], right=["u2"], kind="moved",
                                 status="reviewed")])


class Members(unittest.TestCase):
    def test_links_may_join_anchors_and_units(self):
        b = book()
        validate(b)
        b["alignments"][1]["right"] = ["nowhere"]
        with self.assertRaises(ValueError):
            validate(b)

    def test_moved_needs_both_sides(self):
        b = book()
        b["alignments"][1]["right"] = []
        with self.assertRaises(ValueError):
            validate(b)


def link(i, left, right, kind="parallel", **extra):
    return dict(id=i, left=left, right=right, kind=kind, **extra)


def codes(findings):
    return sorted((f["code"], f["severity"], f.get("link"), f.get("member")) for f in findings)


class Audit(unittest.TestCase):
    L, R = ["l1", "l2", "l3", "l4"], ["r1", "r2", "r3", "r4"]

    def test_cardinality_is_derived(self):
        self.assertEqual([editions.cardinality(link("x", *s)) for s in
                          ((["a"], ["b"]), (["a"], ["b", "c"]), (["a", "b"], []), ([], ["c"]))],
                         ["1:1", "1:n", "n:0", "0:1"])

    def test_reordered_link_passes_only_when_moved(self):
        links = [link("a", ["l1"], ["r2"]), link("b", ["l2"], ["r3"]), link("c", ["l3"], ["r4"]),
                 link("d", ["l4"], ["r1"])]
        self.assertEqual(codes(editions.audit(links, self.L, self.R)), [("out_of_order", "review", "d", None)])
        links[3]["kind"] = "moved"
        self.assertEqual(editions.audit(links, self.L, self.R), [])

    def test_shared_and_missing_members(self):
        links = [link("a", ["l1"], ["r1"]), link("b", ["l1", "l2"], ["r2"], "merged"), link("c", ["l3"], ["r3"])]
        self.assertEqual(codes(editions.audit(links, self.L, self.R)),
                         [("duplicate_member", "error", None, "l1"), ("unaligned_member", "error", None, "l4"),
                          ("unaligned_member", "error", None, "r4")])

    def test_wrong_side_filled_and_wrong_shape(self):
        links = [link("a", ["l1", "l2"], ["r1", "r2"]), link("b", ["l3"], [], "added"),
                 link("c", [], ["r3"], "removed"), link("d", ["l4"], ["r4"], "split")]
        self.assertEqual(codes(editions.audit(links, self.L, self.R)),
                         [("cardinality_mismatch", "error", "b", None), ("cardinality_mismatch", "error", "c", None),
                          ("cardinality_mismatch", "error", "d", None)])

    def test_unit_kinds_and_coarse_links(self):
        units = [dict(id="l1", kind="speaker"), dict(id="r1", kind="line"), dict(id="l2", kind="line"),
                 dict(id="r2", kind="line")]
        links = [link("a", ["l1"], ["r1"]), link("b", ["l2", "l3", "l4"], ["r2", "r3", "r4"])]
        self.assertEqual(codes(editions.audit(links, self.L, self.R, units, coarse=3)),
                         [("coarse", "review", "b", None), ("kind_mismatch", "review", "a", None)])

    def test_median_relative_length_band(self):
        texts = {f"l{i}": "x" * 100 for i in range(7)}
        texts.update({f"r{i}": "y" * n for i, n in enumerate((120, 110, 130, 125, 115, 400, 30))})
        texts.update(short="x" * 10, rs="y" * 300)
        links = [link(f"k{i}", [f"l{i}"], [f"r{i}"]) for i in range(7)] + [link("s", ["short"], ["rs"])]
        found = editions.length_outliers(links, texts.get)
        self.assertEqual([(f["link"], f["ratio"]) for f in found], [("k5", 4.0), ("k6", 0.3)])
        self.assertEqual(found[0]["band"], [round(1.2 / 2.2, 3), round(1.2 * 2.2, 3)])
        self.assertEqual([f["link"] for f in editions.length_outliers(links, texts.get, low=0.5, high=5)],
                         ["k6"])

    def test_speaker_singletons_are_prompted_above_the_floor(self):
        links = [link(f"k{i}", ["l"], ["r"], speaker_left="Messias", speaker_right="Akadiel") for i in range(3)]
        links.append(link("odd", ["l"], ["r"], speaker_left="Messias", speaker_right="Satan"))
        table, prompts = editions.speaker_prompts(links)
        self.assertEqual(table, {"Messias": {"Akadiel": 3, "Satan": 1}})
        self.assertEqual([(p["singleton"], p["dominant"], p["links"]) for p in prompts], [("Satan", "Akadiel", ["odd"])])
        self.assertEqual(editions.speaker_prompts(links, floor=4)[1], [])


if __name__ == "__main__":
    unittest.main()
