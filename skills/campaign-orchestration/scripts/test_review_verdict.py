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

    def test_mention_before_heading_is_not_the_verdict(self):
        text = 'The preflight verdict PASS held.\n\n## Verdict\n\nAPPROVE\n'
        self.assertTrue(self.check(text))

    def test_refusals(self):
        self.assertFalse(self.check('## Verdict\n\nREQUEST CHANGES\n'))
        self.assertFalse(self.check('## Verdict: NOT APPROVED\n'))
        self.assertFalse(self.check('No verdict heading here, APPROVE.\n'))

    def test_missing_file_refuses(self):
        self.assertEqual(main(['x', os.path.join(tempfile.gettempdir(), 'no-such-REVIEW.md')]), 1)


if __name__ == '__main__':
    unittest.main()
