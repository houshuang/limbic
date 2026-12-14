import unittest
from limbic.evidence import anchor, verify
from limbic.evidence.checks import matching_context, number_disputes, reconcile, relocate


class Checks(unittest.TestCase):
    def test_same_total_hides_missing_job(self):
        r = reconcile(["a","b"], ["a","a"], [("a","hold"),("b","kept")])
        self.assertEqual(set(r["issues"]), {"a","b"})
        self.assertEqual(r["resolved"], 0)
        self.assertEqual(reconcile(["a"],["a"],[("a","hold")])["breakdown"], {"hold":1})

    def test_duplicate_decisions_and_unexpected_jobs(self):
        r = reconcile(["a"], ["a","b"], [("a","hold"),("a","keep")])
        self.assertEqual(r["issues"]["a"]["decisions"], 2)
        self.assertEqual(r["issues"]["b"]["expected"], 0)

    def test_page_number_and_year(self):
        a, b = "  12\r\nI 1830 står det.", "I 1845 står det.\n99 "
        diff = number_disputes(a,b,left_printed=12,right_printed=99)
        self.assertEqual(len(diff), 1)
        self.assertTrue(matching_context(a,b,diff[0]))
        for key,text in [("left",a), ("right",b)]:
            token,start,end = diff[0][key][0]
            self.assertEqual(text[start:end], token)

    def test_empty_read_and_fractions(self):
        self.assertTrue(number_disputes("", "1845"))
        self.assertTrue(number_disputes("1,25","1,52"))
        self.assertTrue(number_disputes("3/4","3/7"))
        self.assertFalse(number_disputes("26\nOrd", "Ord", left_printed=26))
        self.assertTrue(number_disputes("Ord 26","Ord",left_printed=26))

    def test_changed_text_drops_prior_review(self):
        ref = dict(anchor("p","Abc",0,3,region=[1,2]),visual=True)
        moved = relocate(ref,"Abc","x Abc")
        self.assertEqual(moved["status"],"candidate")
        self.assertTrue(verify(moved["anchor"],"x Abc"))
        self.assertNotIn("visual",moved["anchor"])
        self.assertEqual(moved["anchor"]["location"],{})
        self.assertEqual(relocate(ref,"Abc","Abc Abc")["status"],"ambiguous")
        self.assertEqual(relocate(ref,"Abc","ABC")["status"],"missing")
        with self.assertRaises(ValueError):
            relocate(ref,"abc","ABC")

    def test_repeated_context(self):
        a, b = "Se 1000 aktive ord", "Se 725 aktive ord"
        self.assertTrue(matching_context(a,b,number_disputes(a,b)[0]))
        c = "725 andre steder"
        self.assertFalse(matching_context(a,c,number_disputes(a,c)[0]))
        self.assertFalse(matching_context(a,"",number_disputes(a,"")[0]))


class CampaignAccounting(unittest.TestCase):
    def test_overlapping_and_unreturned_packets(self):
        from limbic.evidence.checks import reconcile
        r = reconcile(["a", "b", "c"], [("a", "r1")], [("a", "keep")],
                      assignments={"p1": ["a", "b"], "p2": ["b"], "p3": ["z"]})
        self.assertEqual(r["problems"]["double_assigned"], ["b"])
        self.assertEqual(r["problems"]["unassigned"], ["c"])
        self.assertEqual(r["problems"]["stray"], ["z"])
        self.assertEqual(r["problems"]["waiting"], ["p2", "p3"])
        self.assertEqual(r["problems"]["partial"], ["p1"])
        self.assertEqual(r["resolved"], 1)

    def test_second_reading_needs_another_reader(self):
        from limbic.evidence.checks import reconcile
        same = reconcile(["a"], [("a", "duet"), ("a", "duet")], [("a", "keep")], need=2)
        self.assertEqual((same["problems"]["short"], same["problems"]["same_reader"]), (["a"], ["a"]))
        self.assertEqual(same["resolved"], 0)
        two = reconcile(["a"], [("a", "duet"), ("a", "dots")], [("a", "keep")], need=2)
        self.assertEqual((two["resolved"], two["issues"], two["problems"]), (1, {}, {}))

    def test_repeated_and_conflicting_decisions_differ(self):
        from limbic.evidence.checks import reconcile
        twice = reconcile(["a"], ["a"], [("a", "keep"), ("a", "keep")])
        split = reconcile(["a"], ["a"], [("a", "keep"), ("a", "drop")])
        self.assertEqual((twice["problems"], split["problems"]), ({"duplicate": ["a"]}, {"conflict": ["a"]}))
        self.assertEqual((twice["resolved"], twice["breakdown"], split["resolved"]), (0, {}, 0))

    def test_unexpected_return_is_named(self):
        from limbic.evidence.checks import reconcile
        self.assertEqual(reconcile(["a"], ["a", "x"], [("a", "keep")])["problems"], {"unexpected": ["x"]})

    def test_caller_stages_groups_and_gaps(self):
        from limbic.evidence import coverage, missing
        rows = [dict(id="v1-1", volume="v1", ocr=True, visual=True), dict(id="v1-2", volume="v1", ocr=True),
                dict(id="v2-1", volume="v2")]
        self.assertEqual(coverage(rows, stages=("ocr", "visual"), group="volume"),
                         {"v1": {"expected": 2, "ocr": 2, "visual": 1}, "v2": {"expected": 1, "ocr": 0, "visual": 0}})
        self.assertEqual(missing(rows, "visual"), ["v1-2", "v2-1"])

    def test_command_reads_key_files_and_exits_1_on_problems(self):
        import json, subprocess, sys, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "target.tsv").write_text("key\tvolume\na\tv\nb\tv\n")
            (d / "p1.tsv").write_text("key\na\nb\n")
            (d / "back.jsonl").write_text('{"key": "a", "model": "r1", "verdict": "keep"}\n')
            run = subprocess.run([sys.executable, "-m", "limbic.evidence.checks", "--expected", str(d / "target.tsv"),
                                  "--assigned", str(d / "p*.tsv"), "--returned", str(d / "back.jsonl"),
                                  "--reader-field", "model", "--decision-field", "verdict"],
                                 capture_output=True, text=True)
            out = json.loads(run.stdout)
            self.assertEqual((run.returncode, out["resolved"], out["problems"]["partial"]), (1, 1, ["p1"]))
            self.assertEqual(out["issues"]["b"], {"expected": 1, "returned": 0, "decisions": 0})
