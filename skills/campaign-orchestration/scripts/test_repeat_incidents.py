"""Regressions for the repeated incidents of 9 Nov 2026 (lane tooling-repeat-incidents-20261109)."""
import os, subprocess, sys, tempfile, unittest
from pathlib import Path
S = Path(__file__).resolve().parent
SLEEPSAFE = Path.home() / '.agents/bin/sleepsafe.py'

# Runs 1..3 end by SIGTERM, the way a supervisor restarts the worker; run 4 finishes.
RESTARTING_DRIVER = """import os, signal, sys
from pathlib import Path
runs = Path(sys.argv[1]); n = int(runs.read_text()) + 1 if runs.exists() else 1; runs.write_text(str(n))
if n <= 3: os.kill(os.getpid(), signal.SIGTERM)
"""


class DriveLoopRestart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.lane = Path(self.tmp.name).resolve() / 'lane'; self.lane.mkdir()
        (self.lane / 'engine').write_text('none\n')
        # The real installed sleepsafe turns a TERMed child into exit 241 (sys.exit(-15)); a substitute would not.
        self.assertTrue(SLEEPSAFE.is_file(), SLEEPSAFE)

    def loop(self, *flags, min_run='0'):
        runs = self.lane / 'runs'
        argv = ['/bin/bash', str(S / 'drive-loop.sh'), *flags, str(self.lane), 'restart-test', '60', '--',
                sys.executable, '-c', RESTARTING_DRIVER, str(runs)]
        r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                           env={**os.environ, 'SLEEPSAFE': str(SLEEPSAFE), 'DRIVE_LOOP_MIN_RUN': min_run})
        return r, int(runs.read_text())

    def test_three_planned_restarts_are_not_three_failures(self):
        r, runs = self.loop()
        self.assertEqual(r.stdout.count('drive-loop: exit 241'), 3, r.stdout)
        self.assertEqual((r.returncode, runs), (0, 4), r.stdout + r.stderr)
        self.assertEqual((self.lane / 'DRIVER-EXIT').read_text().strip(), '0')
        self.assertFalse((self.lane / 'DRIVER-FAILED.md').exists())

    def test_quick_terminations_are_a_kill_loop_and_still_fail(self):
        r, runs = self.loop(min_run='60')   # each run lasts well under a minute
        self.assertEqual((r.returncode, runs), (241, 3), r.stdout + r.stderr)
        self.assertEqual((self.lane / 'DRIVER-EXIT').read_text().strip(), '241')
        self.assertTrue((self.lane / 'DRIVER-FAILED.md').exists())

    def test_once_job_is_not_rerun_after_termination(self):
        r, runs = self.loop('--once')
        self.assertEqual((r.returncode, runs), (241, 1), r.stdout + r.stderr)
        self.assertTrue((self.lane / 'DRIVER-FAILED.md').exists())


if __name__ == '__main__':
    unittest.main()
