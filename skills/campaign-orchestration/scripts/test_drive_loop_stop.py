"""Stopping a drive-loop ends its whole process tree (20 Nov 13:45: three release_cycle.sh orphans under pid 1).

Runs the real drive-loop.sh and the installed sleepsafe; the driver starts a grandchild in its own session, the
shape sleepsafe itself gives every command.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

S = Path(__file__).resolve().parent
SAFE = Path.home() / '.agents/bin/sleepsafe.py'


def running(marker):
    out = subprocess.run(['ps', '-axo', 'pid=,command='], capture_output=True, text=True).stdout
    return [int(line.split()[0]) for line in out.splitlines() if marker in line and 'ps -axo' not in line]


@unittest.skipUnless(SAFE.is_file(), 'no installed sleepsafe')
class DriveLoopStop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.lane = Path(self.tmp.name).resolve() / 'job'; self.lane.mkdir()
        self.marker = 'drive-loop-stop-' + uuid.uuid4().hex[:12]
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for pid in running(self.marker):
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass

    def start(self):
        # The grandchild's argv carries the marker; it lives in its own session like sleepsafe's child.
        driver = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', "
                  "'import time; time.sleep(300)', %r], start_new_session=True); time.sleep(300)" % self.marker)
        log = (self.lane / 'driver.log').open('w')
        self.addCleanup(log.close)
        proc = subprocess.Popen(['/bin/bash', str(S / 'drive-loop.sh'), '--once', str(self.lane), self.marker, '600', '--',
                                 sys.executable, '-c', driver, self.marker],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, 'SLEEPSAFE': str(SAFE), 'DRIVE_LOOP_STOP_POLL': '1'})
        deadline = time.time() + 20
        while time.time() < deadline and len(running(self.marker)) < 4:   # drive-loop, report, sleepsafe, driver, grandchild
            time.sleep(0.3)
        time.sleep(1.5)   # the attempt's first tree snapshot
        self.assertGreaterEqual(len(running(self.marker)), 4, (self.lane / 'driver.log').read_text())
        return proc

    def gone(self, seconds=25):
        deadline = time.time() + seconds
        while time.time() < deadline and running(self.marker):
            time.sleep(0.3)
        return running(self.marker)

    def test_masked_shell_refusal_is_recorded_as_failure(self):
        # 11 Dec: a trailing echo hid a failed integration check for 5.5 hours.
        result = subprocess.run(['/bin/bash', str(S / 'drive-loop.sh'), '--once', str(self.lane),
                                 self.marker, '30', '--', 'bash', '-c', 'false; echo masked-success'],
                                capture_output=True, text=True, timeout=20,
                                env={**os.environ, 'SLEEPSAFE': str(SAFE)})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual((self.lane / 'DRIVER-EXIT').read_text().strip(), '1')
        self.assertTrue((self.lane / 'DRIVER-FAILED.md').exists())
        self.assertNotIn('masked-success', result.stdout)
        import json
        command = json.loads((self.lane / 'driver.cmd').read_text())['args']
        self.assertNotIn(str(S / 'checked_command.py'), command)

    def test_failure_handling_driver_records_result_and_original_exit_status(self):
        # 11 Dec review: injected errexit killed status=$? drivers before RESULT.md.
        for name, commands in (
                ('status', "bash -c 'exit 3'\nstatus=$?\n"),
                ('pipeline', "bash -c 'exit 3' | cat\nstatus=${PIPESTATUS[0]}\n")):
            with self.subTest(handler=name):
                job = self.lane / name; job.mkdir()
                script = job / 'run.sh'
                result_file = job / 'RESULT.md'
                script.write_text(commands + 'echo "$status" > "$1"\nexit "$status"\n')
                result = subprocess.run(['/bin/bash', str(S / 'drive-loop.sh'), '--once', str(job),
                                         self.marker, '30', '--', 'bash', str(script), str(result_file)],
                                        capture_output=True, text=True, timeout=20,
                                        env={**os.environ, 'SLEEPSAFE': str(SAFE)})
                self.assertTrue(result_file.exists(), result.stdout + result.stderr)
                self.assertEqual(result_file.read_text().strip(), '3')
                self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
                self.assertEqual((job / 'DRIVER-EXIT').read_text().strip(), '3')

    def test_self_matching_wait_refused_before_driver_claim(self):
        result = subprocess.run(['/bin/bash', str(S / 'drive-loop.sh'), '--once', str(self.lane),
                                 self.marker, '30', '--', 'bash', '-c',
                                 'until ! pgrep -f target; do sleep 2; done'],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 65, result.stdout + result.stderr)
        self.assertIn('pgrep', result.stderr)
        self.assertFalse((self.lane / 'driver.pid').exists())

    def test_term_to_drive_loop_ends_grandchild_in_its_own_session(self):
        proc = self.start()
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=40), 143)
        self.assertEqual(self.gone(), [], (self.lane / 'driver.log').read_text())
        self.assertEqual((self.lane / 'DRIVER-EXIT').read_text().strip(), 'term')

    def test_stop_file_ends_running_step_as_a_stop(self):
        proc = self.start()
        (self.lane / 'STOP').write_text('test\n')
        self.assertEqual(proc.wait(timeout=40), 0)
        self.assertEqual(self.gone(), [], (self.lane / 'driver.log').read_text())
        self.assertEqual((self.lane / 'DRIVER-EXIT').read_text().strip(), '0')
        self.assertFalse((self.lane / 'DRIVER-FAILED.md').exists())

    def test_sigkill_of_drive_loop_still_ends_the_tree(self):
        proc = self.start()
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
        self.assertEqual(self.gone(40), [], (self.lane / 'driver.log').read_text())


if __name__ == '__main__':
    unittest.main()
