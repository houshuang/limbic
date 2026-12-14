import copy
import unittest
from limbic.evidence import (anchor, verify, page_record, coverage, validate, changes,
                             find_segments, parallels, checkquote)
from limbic.evidence.__main__ import report


def fixture():
    text = "A poem in two parts."
    page = page_record("vol", 1, text=text, transcribed=True)
    return dict(format=1, sources=[dict(id="vol", family="med", work="Poem",
                                        uri="urn:1", edition="a", access="private", expected=1)],
                pages=[page], passages=[dict(id="opening")],
                anchors=[dict(id="a", **anchor(page["id"], text, 2, 6))],
                claims=[dict(id="c", basis="mediated", via="Critic", text="A reading",
                             anchors=["a"], passages=["opening"])], relations=[])


class Evidence(unittest.TestCase):
    def test_recheck(self):
        b = fixture()
        self.assertEqual(report(b)["families"], {"c": ["med"]})
        self.assertTrue(verify(b["anchors"][0], "A poem in two parts."))
        self.assertFalse(verify(b["anchors"][0], "A poem in three parts."))
        self.assertEqual(changes(b, copy.deepcopy(b)), {})
        new = copy.deepcopy(b)
        new["pages"][0]["sha256"] = "changed"
        self.assertEqual(changes(b, new)["claims"], ["c"])
        with self.assertRaises(ValueError):
            validate(new)

    def test_mediation(self):
        b = fixture()
        del b["claims"][0]["via"]
        with self.assertRaises(ValueError):
            validate(b)

    def test_gaps(self):
        rows = [page_record("v", 1, failure="access denied")]
        self.assertEqual(coverage(rows)["v"]["transcribed"], 0)
        with self.assertRaises(ValueError):
            coverage(rows * 2)
        b = fixture()
        b["sources"][0]["expected"] = 4
        with self.assertRaises(ValueError):
            report(b)

    def test_candidates(self):
        self.assertFalse(checkquote("my-\nword", "myword"))
        self.assertTrue(checkquote("two\nwords", "two words"))
        self.assertEqual(find_segments([(1,"some ex-\nample"), (2,"second part")],
                                       "some example … second part"), [1, 2])
        self.assertFalse(find_segments([(1, "fragment")], "frag"))
        self.assertFalse(parallels({1:"ab cd", 2:"ab cd"}, {4:"ab cd"}, 2))
        self.assertEqual(parallels({1:"hi old"}, {2:"hi new"}, 2, {"old":"new"})[0]["right"], 2)

    def test_relations(self):
        b = fixture()
        b["relations"] = [{"from":"c","to":"missing","kind":"supports","reason":"test"}]
        with self.assertRaises(ValueError):
            validate(b)
        b["relations"] = []
        b["alignments"] = [dict(passage="opening", left=["vol:1"], right=[],
                                kind="unknown", status="unresolved")]
        validate(b)
        b["alignments"][0]["kind"] = "parallel"
        with self.assertRaises(ValueError):
            validate(b)

    def test_direct_source_is_not_independent_of_quotation(self):
        b = fixture()
        b["sources"].append(dict(id="original", family="critic", work="Essay",
                                 uri="urn:2", edition="b", access="private"))
        b["claims"][0]["reported_source"] = "original"
        self.assertEqual(validate(b)["c"], ["critic"])
        new = copy.deepcopy(b)
        new["sources"][1]["uri"] = "urn:3"
        self.assertEqual(changes(b, new)["claims"], ["c"])

    def test_missing_page_does_not_pass_on_count_alone(self):
        b = fixture()
        b["pages"][0].update(scan=2, id="vol:2")
        with self.assertRaises(ValueError):
            report(b)

    def test_matching_preserves_witnesses(self):
        from limbic.evidence import common_span
        pair = common_span("a", "Once a King, then", "b", "a king then!", minimum=3)
        self.assertEqual(pair["left"]["quote"], "a King, then")
        self.assertEqual(pair["right"]["quote"], "a king then")
        self.assertIsNone(common_span("a", "same", "b", "same"))


class ProjectRecords(unittest.TestCase):
    """Keys a project adds to the graph must show up in the change report."""

    def book(self):
        b = fixture()
        b.update(tasks=[dict(id="read-vol", target="vol", state="new")],
                 reader_references=[dict(section="intro", url="urn:1")],
                 reader_hash="abc")
        return b

    def test_added_keys_report_changed_ids(self):
        b = self.book()
        new = copy.deepcopy(b)
        new["tasks"][0]["state"] = "done"
        new["tasks"].append(dict(id="read-other", target="vol", state="new"))
        self.assertEqual(changes(b, new), {"tasks": ["read-other", "read-vol"]})

    def test_records_without_ids_and_scalars_ask_for_a_rebuild(self):
        b = self.book()
        new = copy.deepcopy(b)
        new["reader_references"][0]["url"] = "urn:2"
        new["reader_hash"] = "def"
        self.assertEqual(changes(b, new), {"reader_references": ["rebuild"],
                                           "reader_hash": ["rebuild"]})

    def test_key_present_on_one_side_only(self):
        b = self.book()
        new = copy.deepcopy(b)
        del new["tasks"]
        self.assertEqual(changes(b, new), {"tasks": ["read-vol"]})

    def test_sources_are_cited_queued_or_explained(self):
        b = self.book()
        self.assertEqual(report(b)["unaccounted"], [])
        extra = dict(b["sources"][0], id="unread", expected=None)
        b["sources"].append(extra)
        self.assertEqual(report(b)["unaccounted"], ["unread"])
        b["tasks"].append(dict(id="read-unread", target="unread", state="new"))
        self.assertEqual(report(b)["unaccounted"], [])
        b["tasks"].pop()
        extra["disposition"] = "Same text as vol; not read separately."
        self.assertEqual(report(b)["unaccounted"], [])
