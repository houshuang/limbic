"""11 Dec 05:58: HANDLED must not hide a worker that still needs retirement/relaunch."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPT = Path(__file__).with_name('lane-keeper.py')
FIXTURE = Path(__file__).with_name('fixtures') / 'worker-handoff/HANDOFF.md'


class WorkerAck(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.worker = Path(temp.name)
        (self.worker / 'HANDOFF.md').write_text(FIXTURE.read_text())

    def ack(self, remote=False):
        env = dict(os.environ)
        destination = str(self.worker)
        if remote:
            shim = self.worker / 'ssh'
            shim.write_text('#!/bin/sh\nwhile [ "$#" -gt 1 ]; do shift; done\nexec /bin/sh -c "$1"\n')
            shim.chmod(0o755)
            env['PATH'] = str(self.worker) + os.pathsep + env['PATH']
            destination = 'fixture:' + destination
        return subprocess.run([sys.executable, str(SCRIPT), 'ack', destination, 'handled'],
                              capture_output=True, text=True, env=env)

    def test_idle_handoff_cannot_be_acknowledged_as_finished(self):
        result = self.ack()
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('RETIRED', result.stdout + result.stderr)
        self.assertIn('relaunch', result.stdout + result.stderr)
        self.assertFalse((self.worker / 'HANDLED').exists())

    def test_remote_ack_cannot_bypass_the_worker_guard(self):
        result = self.ack(remote=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse((self.worker / 'HANDLED').exists())

    def test_queue_root_with_an_old_handoff_note_can_be_acknowledged(self):
        # IDLE-CAPACITY is filed against the folder holding QUEUE.md, which is not a worker.
        (self.worker / 'QUEUE.md').write_text('# Queue\n')
        result = self.ack()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.worker / 'HANDLED').exists())

    def test_retirement_with_reason_and_completed_work_can_be_acknowledged(self):
        (self.worker / 'RETIRED').write_text('Coordinator committed the work; no continuation remains.\n')
        self.assertEqual(self.ack().returncode, 0)
        self.assertEqual(self.ack(remote=True).returncode, 0)
        (self.worker / 'DONE.md').write_text('Completed.\n')
        self.assertEqual(self.ack().returncode, 0)

    def test_stale_or_empty_retirement_and_dead_relaunch_do_not_count(self):
        retired = self.worker / 'RETIRED'
        retired.write_text('')
        self.assertEqual(self.ack().returncode, 2)
        retired.write_text('Old retirement')
        os.utime(retired, (1, 1))
        (self.worker / 'pid').write_text('99999999')
        self.assertEqual(self.ack().returncode, 2)

    def test_live_session_relaunched_after_handoff_can_be_acknowledged(self):
        handoff = self.worker / 'HANDOFF.md'
        old = time.time() - 60
        os.utime(handoff, (old, old))
        pid = self.worker / 'pid'
        pid.write_text(str(os.getpid()))
        self.assertEqual(self.ack().returncode, 0)
        self.assertEqual(self.ack(remote=True).returncode, 0)
        os.utime(pid, (old - 1, old - 1))
        self.assertEqual(self.ack().returncode, 2)

    def test_driver_started_before_the_handoff_is_still_a_continuation(self):
        job = self.worker / 'job'
        job.mkdir()
        marker = job / 'driver.pid'
        marker.write_text(str(os.getpid()))
        later = time.time() + 60
        os.utime(self.worker / 'HANDOFF.md', (later, later))
        self.assertEqual(self.ack().returncode, 0)
        self.assertEqual(self.ack(remote=True).returncode, 0)
        marker.write_text('99999999')
        self.assertEqual(self.ack().returncode, 2)


if __name__ == '__main__':
    unittest.main()
