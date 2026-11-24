import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from review_verdict import approved, main, verdict  # noqa: E402


class ReviewVerdictTest(unittest.TestCase):
    def check(self, text):
        return approved(verdict(text))

    def test_formats_in_use(self):
        self.assertTrue(self.check('# Review\n\n## Verdict\n\nAPPROVE\n'))
        self.assertTrue(self.check('## VERDICT: APPROVE\n'))
        self.assertTrue(self.check('**Verdict: APPROVE.**\n'))
        self.assertTrue(self.check('## Verdict\n\nAPPROVE after 2 must-fix\n'))
        self.assertTrue(self.check('**Verdict: approve after one must-fix.**\n'))
        self.assertTrue(self.check('**Verdict: APPROVE.** No rows to drop, no must-fixes.\n'))
        self.assertTrue(self.check('## Verdict\n\nAPPROVE (plain; no must-fixes)\n'))

    def test_mention_before_heading_is_not_the_verdict(self):
        text = 'The preflight verdict PASS held.\n\n## Verdict\n\nAPPROVE\n'
        self.assertTrue(self.check(text))

    def test_refusals(self):
        self.assertFalse(self.check('## Verdict\n\nREQUEST CHANGES\n'))
        self.assertFalse(self.check('## Verdict: NOT APPROVED\n'))
        self.assertFalse(self.check('No verdict heading here, APPROVE.\n'))

    def test_qualified_or_negated_approval_refuses(self):
        # readers-continue-20261117: the reviewer held the lane back in the same line.
        self.assertFalse(self.check('Verdict: **APPROVE static implementation; validation remains pending.**\n'))
        self.assertFalse(self.check('## Verdict\n\nHOLD 1234abcd as written; approve a new head\n'))
        self.assertFalse(self.check('## Verdict: DISAPPROVE\n'))

    def test_missing_file_refuses(self):
        self.assertEqual(main(['x', os.path.join(tempfile.gettempdir(), 'no-such-REVIEW.md')]), 1)


if __name__ == '__main__':
    unittest.main()
