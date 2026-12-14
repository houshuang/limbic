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


if __name__ == "__main__":
    unittest.main()
