import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import budget

POLICY = {'reserve': {'codex': 0}, 'slack': 5, 'pacing': {'codex': 'ceiling'}, 'mode': {'codex': 'normal'}}


class GateAtLine(unittest.TestCase):
    def snap(self, used):
        # Real 20 Nov snapshot shape: account at 100% with no rate_limit_reached_type logged.
        return {'engine': 'codex', 'used': used, 'window_min': 10080, 'resets_at': 2_000_000.0, 't': 1_000_000.0}

    def test_full_line_refuses(self):
        ok, why, _ = budget.gate('codex', P=POLICY, t=1_000_100.0, snap=self.snap(100.0))
        self.assertFalse(ok, why)

    def test_below_line_allows(self):
        ok, why, _ = budget.gate('codex', P=POLICY, t=1_000_100.0, snap=self.snap(60.0))
        self.assertTrue(ok, why)


if __name__ == '__main__':
    unittest.main()
