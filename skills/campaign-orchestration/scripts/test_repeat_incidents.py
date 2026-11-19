"""Regressions for the repeated incidents of 9 Nov 2026 (lane tooling-repeat-incidents-20261109)."""
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
S = Path(__file__).resolve().parent
import test_lane_keeper as fixture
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


class RootClaudeResume(unittest.TestCase):
    """claude as root refuses --dangerously-skip-permissions/bypassPermissions unless IS_SANDBOX is set (alif)."""
    run_script = fixture.ClaudeEngineTest.run_script
    claude_session = fixture.ClaudeEngineTest.claude_session

    def setUp(self):
        fixture.ClaudeEngineTest.setUp(self)
        # The keeper's environment need not carry IS_SANDBOX (a systemd drop-in did; the scripts must not rely on it).
        self.env.pop('IS_SANDBOX', None)
        (self.bin / 'claude').write_text(
            '#!/usr/bin/env python3\nimport json,os,sys\n'
            'if os.geteuid() == 0 and not os.environ.get("IS_SANDBOX"):\n'
            '    print("--dangerously-skip-permissions cannot be used with root/sudo privileges for security reasons",'
            ' file=sys.stderr); sys.exit(1)\n'
            f'open({str(self.calls)!r},"a").write(json.dumps({{"bin":"claude","argv":sys.argv[1:],'
            '"sandbox":os.environ.get("IS_SANDBOX")})+"\\n")\n')
        self.expected = '1' if os.geteuid() == 0 else None

    def test_resume_sets_is_sandbox_as_root(self):
        sid = '11111111-2222-3333-4444-555555555555'
        (self.d / 'codex.log').write_text(f'session id: {sid}\n'); (self.d / 'model').write_text('opus high\n')
        self.claude_session(sid)
        calls = self.run_script('resume.sh', str(self.C), 'lane', str(self.msg))
        self.assertEqual([(c['bin'], c['sandbox']) for c in calls], [('claude', self.expected)])
        self.assertNotIn('cannot be used with root', (self.d / 'codex.log').read_text())

    def test_launch_sets_is_sandbox_as_root(self):
        calls = self.run_script('launch.sh', 'lane', 'opus')
        self.assertEqual([(c['bin'], c['sandbox']) for c in calls], [('claude', self.expected)])


class CodexResumeModel(unittest.TestCase):
    """A resumed Codex session runs on the lane's model, not on the default of ~/.codex/config.toml (skard, 19 Nov 2026)."""
    run_script = fixture.ClaudeEngineTest.run_script

    def setUp(self):
        fixture.ClaudeEngineTest.setUp(self)
        self.env['CODEX_HOME'] = str(self.root / 'codex-home')

    def codex_session(self):
        sid = '01a1f33b-6a6a-7a90-94e7-4c28ac0b5eb0'
        f = self.root / f'codex-home/sessions/2026/11/19/rollout-{sid}.jsonl'; f.parent.mkdir(parents=True)
        f.write_text(json.dumps({'type': 'session_meta', 'payload': {'id': sid}}) + '\n')
        return sid

    def test_resume_passes_the_lane_model_and_effort(self):
        sid = self.codex_session()
        (self.d / 'codex.log').write_text(f'session id: {sid}\n'); (self.d / 'model').write_text('gpt-6.1-sol medium\n')
        calls = self.run_script('resume.sh', str(self.C), 'lane', str(self.msg))
        self.assertEqual([c['bin'] for c in calls], ['codex'])
        argv = calls[0]['argv']
        self.assertEqual(argv[:2], ['exec', 'resume'])
        self.assertEqual(argv[argv.index('-m') + 1], 'gpt-6.1-sol')
        self.assertEqual(argv[argv.index('-c') + 1], 'model_reasoning_effort=medium')
        self.assertEqual(argv[-2:], [sid, 'MESSAGE-FIXTURE'])

    def test_resume_without_a_model_file_keeps_the_codex_default(self):
        sid = self.codex_session()
        (self.d / 'codex.log').write_text(f'session id: {sid}\n')
        argv = self.run_script('resume.sh', str(self.C), 'lane', str(self.msg))[0]['argv']
        self.assertNotIn('-m', argv); self.assertEqual(argv[-2:], [sid, 'MESSAGE-FIXTURE'])

class DriverFailedMessagePerLane(unittest.TestCase):
    """Two drivers failing in one tick: each lane's resume reads its own report, not the last one written
    (skard, 19 Nov 2026: the Bergen session was sent the FB-610 lane's failure report)."""
    setUp = fixture.FrictionTest.setUp
    lane = fixture.FrictionTest.lane

    def test_each_lane_keeps_its_own_failure_message(self):
        from unittest import mock
        C, first = self.lane(); second = C / 'other'; second.mkdir(); (second / 'pid').write_text('99999999')
        for d in (first, second):
            job = d / 'job'; job.mkdir(); (job / 'driver.pid').write_text('99999999')
            (job / 'DRIVER-FAILED.md').write_text('# Driver failure\nKeyError')
        with mock.patch.object(fixture.lk, 'owns_process', return_value=True), mock.patch.object(self.K, 'resume') as resume:
            self.K.tend(C, first); self.K.tend(C, second)
        sent = {call.args[1].name: call.args[2].read_text() for call in resume.call_args_list}
        self.assertEqual(set(sent), {'lane', 'other'})
        for name, d in (('lane', first), ('other', second)):
            self.assertIn(str(d / 'job/DRIVER-FAILED.md'), sent[name])

if __name__ == '__main__':
    unittest.main()
