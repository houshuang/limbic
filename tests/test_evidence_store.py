import copy
import json
import unittest

from limbic.evidence import anchor, page_record
from limbic.evidence import store


def book():
    text = "A poem in two parts."
    page = page_record("vol", 1, text=text, transcribed=True)
    return dict(format=1,
                sources=[dict(id="vol", family="med", work="Poem", uri="urn:1", edition="a",
                              access="private", expected=1),
                         dict(id="other", family="crit", work="Essay", uri="urn:2", edition="b",
                              access="private")],
                pages=[page], passages=[dict(id="opening"), dict(id="close")],
                anchors=[dict(id="a", **anchor(page["id"], text, 2, 6))],
                claims=[dict(id=c, basis="direct", text="A reading", anchors=["a"], passages=["opening"])
                        for c in ("c", "d")],
                relations=[{"from": "c", "to": "d", "kind": "supports", "reason": "same"}],
                alignments=[dict(id="al", passage="close", left=["vol:1"], right=[], kind="removed",
                                 status="candidate")],
                scene_traversals=[dict(id="s1", passage="opening")],
                tasks=[dict(id="read-other", target="other", state="new")])


EXTRA = {"format": 1, "kinds": {
    "scene_traversals": {"key": "id", "refs": {"passage": "passages"}},
    "tasks": {"key": "id", "refs": {"target": ["sources", "pages", "passages", "anchors"]}},
    "reader_references": {"key": ["section", "url"]}}}


class Schema(unittest.TestCase):
    def test_normalised_form(self):
        s = store.load_schema(EXTRA)
        self.assertEqual(s["kinds"]["tasks"]["refs"]["target"],
                         {"kinds": ["sources", "pages", "passages", "anchors"], "invalidates": False})
        self.assertEqual(s["kinds"]["reader_references"]["key"], ["section", "url"])
        self.assertEqual(store.load_schema(s), s)
        self.assertEqual(store.record_id({"section": "intro", "url": "u"}, s["kinds"]["reader_references"]),
                         "intro|u")
        self.assertIsNone(store.record_id({"section": "intro"}, s["kinds"]["reader_references"]))


class Changes(unittest.TestCase):
    def test_extra_kind_follows_its_reference(self):
        b = book()
        new = copy.deepcopy(b)
        new["passages"][0]["title"] = "Opening"
        out = store.changes(b, new, EXTRA)
        self.assertEqual(out["scene_traversals"], ["s1"])
        self.assertEqual(out["claims"], ["c", "d"])
        self.assertNotIn("scene_traversals", store.changes(b, new))

    def test_removed_target_found_from_a_state_file(self):
        b = book()
        before = json.loads(json.dumps(store.state(b, EXTRA)))
        new = copy.deepcopy(b)
        del new["sources"][1]
        self.assertEqual(store.changes(before, new, EXTRA), {"sources": ["other"], "tasks": ["read-other"]})
        self.assertEqual(store.changes(before, store.state(b, EXTRA), EXTRA), {})

    def test_invalidating_reference_dirties_its_passage(self):
        b = book()
        new = copy.deepcopy(b)
        new["alignments"][0]["status"] = "reviewed"
        out = store.changes(b, new)
        self.assertEqual((out["alignments"], out["passages"]), (["al"], ["close"]))
        new = copy.deepcopy(b)
        new["pages"][0]["sha256"] = "changed"
        self.assertEqual(store.changes(b, new)["passages"], ["close"])

    def test_composite_key_reports_removed_and_added(self):
        b = book()
        new = copy.deepcopy(b)
        new["relations"][0]["kind"] = "contests"
        self.assertEqual(store.changes(b, new), {"relations": ["c|d|contests", "c|d|supports"]})
        new = copy.deepcopy(b)
        new["claims"][1]["text"] = "Another reading"
        self.assertEqual(store.changes(b, new)["relations"], ["c|d|supports"])

    def test_rows_without_a_declared_key_get_content_ids(self):
        b = book()
        del b["alignments"][0]["id"]
        new = copy.deepcopy(b)
        new["alignments"][0]["status"] = "reviewed"
        out = store.changes(b, new)
        self.assertEqual(len(out["alignments"]), 2)
        self.assertTrue(all(i.startswith("#") for i in out["alignments"]))
        self.assertEqual(out["passages"], ["close"])

    def test_conflicting_duplicate_key_is_refused(self):
        b = book()
        b["relations"].append(dict(b["relations"][0], reason="other"))
        with self.assertRaises(ValueError):
            store.state(b)


if __name__ == "__main__":
    unittest.main()
