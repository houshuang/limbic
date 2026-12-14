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

    def test_command_compares_a_state_file_with_a_book(self):
        import subprocess, sys, tempfile
        from pathlib import Path
        b = book()
        new = copy.deepcopy(b)
        new["claims"][0]["text"] = "Changed"
        with tempfile.TemporaryDirectory() as d:
            old, cur = Path(d, "state.json"), Path(d, "book.json")
            old.write_text(json.dumps(store.state(b)))
            cur.write_text(json.dumps(new))
            run = subprocess.run([sys.executable, "-m", "limbic.evidence", str(old), str(cur)],
                                 capture_output=True, text=True)
        self.assertEqual(json.loads(run.stdout), {"claims": ["c"], "relations": ["c|d|supports"]})

    def test_conflicting_duplicate_key_is_refused(self):
        b = book()
        b["relations"].append(dict(b["relations"][0], reason="other"))
        with self.assertRaises(ValueError):
            store.state(b)


AURISPA = {"schema_version": "1.0.0", "table_order": ["editions", "notes"], "tables": {
    "editions": {"primary_key": "edition_id", "fields": {
        "edition_id": {"type": "text", "required": True},
        "year": {"type": "integer", "required": True},
        "kind": {"type": "text", "required": True, "enum": ["critical", "school"]},
        "url": {"type": "text", "nullable": True}}},
    "notes": {"primary_key": "note_id", "fields": {
        "note_id": {"type": "text", "required": True},
        "edition_id": {"type": "text", "required": True, "foreign_key": ["editions", "edition_id"]},
        "body": {"type": "text", "required": True, "allow_empty": True},
        "tags": {"type": "json_array", "required": True}}}}}


class Shards(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.schema = store.load_schema(AURISPA)

    def tearDown(self):
        self.tmp.cleanup()

    def shard(self, kind, name, rows):
        path = self.dir / kind / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_aurispa_schema_and_closed_kinds(self):
        self.assertEqual(self.schema["kinds"]["notes"]["refs"]["edition_id"]["kinds"], ["editions"])
        self.assertTrue(self.schema["kinds"]["notes"]["closed"])
        self.shard("editions", "core.jsonl", [dict(edition_id="e1", year=1867, kind="critical", url=None)])
        self.shard("notes", "a.jsonl", [dict(note_id="n1", edition_id="e1", body="", tags=[]),
                                        dict(note_id="n2", edition_id="e1", body="x", tags=[], extra=1)])
        records, errors = store.load(self.dir, self.schema)
        self.assertEqual(errors, [])
        self.assertEqual([len(records[k]) for k in ("editions", "notes")], [1, 2])
        self.assertEqual(store.validate(records, self.schema), ["notes/a.jsonl:2: unknown field(s): extra"])

    def test_values_references_and_rules(self):
        records = {"editions": [dict(edition_id="e1", year="1867", kind="other", url="")],
                   "notes": [dict(note_id="n1", edition_id="e9", tags=[]),
                             dict(note_id="n1", edition_id="e1", body="b", tags=[])]}
        errors = store.validate(records, self.schema, rules=[lambda r: ["project rule"]])
        self.assertEqual(errors, ["editions:1: year must be integer",
                                  "editions:1: kind 'other' is outside its vocabulary",
                                  "editions:1: url may not be empty",
                                  "notes:1: missing required field 'body'",
                                  "notes:2: duplicate key 'n1'",
                                  "notes:1: edition_id='e9' does not exist in editions",
                                  "project rule"])

    def test_unsorted_keys_inside_a_shard(self):
        self.shard("editions", "a.jsonl", [dict(edition_id="e2", year=1, kind="school"),
                                           dict(edition_id="e1", year=1, kind="school")])
        self.shard("editions", "b.jsonl", [dict(edition_id="e0", year=1, kind="school"), [1]])
        records, errors = store.load(self.dir, self.schema)
        self.assertEqual(errors, ["editions/a.jsonl:2: key 'e1' is not after 'e2'",
                                  "editions/b.jsonl:2: not a JSON object"])
        self.assertEqual(len(records["editions"]), 3)

    def test_write_sorts_and_loads_back(self):
        rows = [dict(edition_id=k, year=1, kind="school") for k in ("e2", "e1")]
        path = store.write(self.dir, "editions", rows, self.schema, shard="core.generated")
        self.assertEqual(path.name, "core.generated.jsonl")
        records, errors = store.load(self.dir, self.schema)
        self.assertEqual((errors, [r["edition_id"] for r in records["editions"]]), ([], ["e1", "e2"]))
        self.assertEqual(store.changes(records, {"editions": rows}, self.schema), {})
        with self.assertRaises(ValueError):
            store.write(self.dir, "editions", rows * 2, self.schema)

    def test_sqlite_read_model(self):
        import sqlite3
        records = {"editions": [dict(edition_id="e1", year=1867, kind="critical", url=None)],
                   "notes": [dict(note_id="n2", edition_id="e1", body="", tags=["a"]),
                             dict(note_id="n1", edition_id="e1", body="b", tags=[])]}
        db = self.dir / "out" / "store.sqlite"
        counts = store.build_sqlite(records, self.schema, db, "CREATE VIEW v AS SELECT note_id FROM notes;")
        self.assertEqual(counts, {"editions": 1, "notes": 2})
        con = sqlite3.connect(db)
        self.assertEqual(con.execute("SELECT tags FROM notes WHERE note_id='n2'").fetchone(), ('["a"]',))
        self.assertEqual(con.execute("SELECT count(*) FROM v").fetchone(), (2,))
        con.close()
        before = db.read_bytes()
        records["notes"].append(dict(note_id="n3", edition_id="e9", body="", tags=[]))
        with self.assertRaises(ValueError):
            store.build_sqlite(records, self.schema, db)
        self.assertEqual(db.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in db.parent.iterdir()), ["store.sqlite"])
        b = book()
        counts = store.build_sqlite(b, {"format": 1, "kinds": {k: store.BUILTIN["kinds"][k]
                                                               for k in ("sources", "pages", "relations")}}, db)
        self.assertEqual(counts, {"sources": 2, "pages": 1, "relations": 1})

    def test_check_refs_in_a_book(self):
        b = book()
        b["tasks"].append(dict(id="read-x", target="nowhere", state="new"))
        b["claims"][0]["anchors"].append("missing")
        self.assertEqual(store.check_refs(b, EXTRA), ["claims:1: anchors='missing' does not exist in anchors",
                                                      "tasks:2: target='nowhere' does not exist in "
                                                      "sources, pages, passages or anchors"])


if __name__ == "__main__":
    unittest.main()
