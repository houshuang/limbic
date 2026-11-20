"""One live session per lane (20 Nov 12:10: two `claude --resume` copies of fb727 worked in one worktree)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

S = Path(__file__).resolve().parent


class LiveSessionLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.lane = Path(self.tmp.name).resolve() / 'campaign/lane'; self.lane.mkdir(parents=True)
        self.env = {**os.environ, 'LANE_REGISTRY_DIR': str(Path(self.tmp.name) / 'no-registry')}

    def first_session(self, seconds=30):
        proc = subprocess.Popen([sys.executable, str(S / 'deliverables.py'), 'session', str(self.lane), '--',
                                 sys.executable, '-c', f'import time; time.sleep({seconds})'],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.env)
        self.addCleanup(lambda: (proc.kill(), proc.wait()))
        lock = self.lane / 'session.live.lock'
        holder = lambda: lock.read_text().strip() if lock.exists() else ''
        deadline = time.time() + 10
        while time.time() < deadline and holder() != str(proc.pid):
            time.sleep(0.1)
        self.assertEqual(holder(), str(proc.pid))
        return proc

    def test_second_session_wrapper_refuses_and_keeps_live_pid(self):
        first = self.first_session()
        (self.lane / 'pid').write_text('999999\n')   # what the second launcher's `echo $! > pid` leaves
        r = subprocess.run([sys.executable, str(S / 'deliverables.py'), 'session', str(self.lane), '--',
                            sys.executable, '-c', 'open("ran", "w").close()'],
                           cwd=self.tmp.name, capture_output=True, text=True, timeout=20, env=self.env)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn('already has a live session', r.stdout)
        self.assertFalse((Path(self.tmp.name) / 'ran').exists())
        self.assertFalse((self.lane / 'SESSION-EXIT').exists())
        self.assertEqual((self.lane / 'pid').read_text().strip(), str(first.pid))

    def test_guard_refuses_resume_while_session_wrapper_lives(self):
        self.first_session()
        sentinel = Path(self.tmp.name) / 'spawned'
        r = subprocess.run([sys.executable, str(S / 'session_guard.py'), str(self.lane), '--',
                            sys.executable, '-c', f'open({str(sentinel)!r}, "w").close()'],
                           capture_output=True, text=True, timeout=20, env=self.env)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn('session.live.lock', r.stdout)
        self.assertFalse(sentinel.exists())

    def test_lock_is_released_when_the_session_ends(self):
        first = self.first_session(seconds=0.5)
        first.wait(timeout=20)
        sentinel = Path(self.tmp.name) / 'spawned'
        r = subprocess.run([sys.executable, str(S / 'session_guard.py'), str(self.lane), '--',
                            sys.executable, '-c', f'open({str(sentinel)!r}, "w").close()'],
                           capture_output=True, text=True, timeout=20, env=self.env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(sentinel.exists())


if __name__ == '__main__':
    unittest.main()
