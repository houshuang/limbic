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
