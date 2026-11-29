"""Regression tests for the 29 Nov 2026 orchestration overhaul (ADR 0015)."""
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import limits  # noqa: E402
import overseer  # noqa: E402
import report  # noqa: E402


def load_keeper():
    spec = importlib.util.spec_from_file_location('lane_keeper_mod', HERE / 'lane-keeper.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TwoTierLimitsTest(unittest.TestCase):
    def test_lane_tier_uses_lane_disk_free_gib(self):
        lim = {'disk_free_gib': 30, 'lane_disk_free_gib': 15, 'memory_pressure_max': 2}
        usage = mock.Mock(free=20 * 2**30)
        with mock.patch.object(limits.shutil, 'disk_usage', return_value=usage), \
             mock.patch.object(limits.subprocess, 'check_output', return_value='1\n'):
            ok_default, why_default = limits.room(lim, tier='default')
            ok_lane, why_lane = limits.room(lim, tier='lane')
        self.assertFalse(ok_default)
        self.assertIn('need 30', why_default)
        self.assertTrue(ok_lane)
        self.assertIn('need 15', why_lane)


class KeeperCapacityLimitsAndKeyTest(unittest.TestCase):
    def setUp(self):
        self.lk = load_keeper()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'repo').mkdir()
        (self.root / 'state').mkdir()
        (self.root / 'camp').mkdir()
        self.q = self.root / 'state' / 'QUEUE.md'
        self.q.write_text('- [ ] real task\n')
        self.lim = self.root / 'state' / 'limits.json'
        self.lim.write_text(json.dumps({'disk_free_gib': 30, 'lane_disk_free_gib': 15, 'memory_pressure_max': 2}))
        self.cfg = self.root / 'c.json'
        self.cfg.write_text(json.dumps({
            'repo': str(self.root / 'repo'),
            'campaigns': [str(self.root / 'camp')],
            'state': str(self.root / 'state'),
            'capacity': {
                'queue': str(self.q),
                'target_lanes': 2,
                'every_minutes': 0,
                'limits_file': str(self.lim),
            },
        }))

    def test_limits_refusal_emits_capacity_held_not_idle_capacity(self):
        K = self.lk.Keeper(self.cfg)
        K.dry = True
        with mock.patch.object(limits, 'room', return_value=(False, '10 GiB free (need 15), memory pressure 1 (max 2)')):
            K.capacity_event()
            K.capacity_event()
        kinds = [e['kind'] for e in K.st['events'].values()]
        self.assertEqual(kinds, ['CAPACITY-HELD'])
        self.assertIn('capacity-held|limits', K.st['events'])

        # Once room returns, IDLE-CAPACITY resumes with a stable key (no timestamp churn).
        with mock.patch.object(limits, 'room', return_value=(True, '25 GiB free (need 15), memory pressure 1 (max 2)')):
            K.capacity_event()
            K.st['capacity']['last'] = 0
            K.capacity_event()
        idle_keys = [k for k, e in K.st['events'].items() if e['kind'] == 'IDLE-CAPACITY']
        self.assertEqual(idle_keys, ['capacity|queue'])


class OverseerSplitBrainAndAnomalyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        (self.d / 'repo' / 'state').mkdir(parents=True)
        (self.d / 'state' / 'keeper').mkdir(parents=True)
        (self.d / 'camp').mkdir()
        (self.d / 'PROMPT.md').write_text('now {NOW}; report {REPORT}')
        self.cfg = self.d / 'c.json'
        self.cfg.write_text(json.dumps({
            'repo': str(self.d / 'repo'),
            'state': str(self.d / 'state'),
            'campaigns': [str(self.d / 'camp')],
            'overseer': {
                'prompt': str(self.d / 'PROMPT.md'),
                'state': str(self.d / 'ov'),
                'report': str(self.d / 'OVERSEER.md'),
                'skip_if_coordinator_live': True,
                'quiet_interval_minutes': 240,
            },
        }))

    def test_skips_when_coordinator_lease_active(self):
        (self.d / 'state' / 'keeper' / 'LEASE').write_text(json.dumps({
            'owner': 'coord', 'until': time.time() + 600
        }))
        with mock.patch.object(overseer, 'budget_ok', return_value=(True, 'claude: OK')), \
             mock.patch.object(overseer.subprocess, 'run') as run:
            overseer.run(self.cfg)
            run.assert_not_called()

    def test_quiet_interval_skips_when_healthy_and_runs_on_anomaly(self):
        ov = self.d / 'ov'; ov.mkdir()
        (ov / 'last.json').write_text(json.dumps({'t': time.time() - 600, 'exit': 0}))
        with mock.patch.object(overseer, 'budget_ok', return_value=(True, 'claude: OK')), \
             mock.patch.object(overseer.subprocess, 'run') as run:
            overseer.run(self.cfg)
            run.assert_not_called()

        # Trigger a deterministic anomaly: red main-check.json
        (self.d / 'repo' / 'state' / 'main-check.json').write_text(json.dumps({
            'status': 'red', 'head': 'abcdef123456', 'blocking_items': 2
        }))
        seen = {}
        def fake(cmd, **kw):
            seen['prompt'] = cmd[2]
            return mock.Mock(returncode=0)
        with mock.patch.object(overseer, 'budget_ok', return_value=(True, 'claude: OK')), \
             mock.patch.object(overseer.subprocess, 'run', side_effect=fake):
            overseer.run(self.cfg)
        self.assertIn('main-check RED', seen['prompt'])

    def test_review_prompt_forbids_should_fix_lists(self):
        self.assertIn('Do NOT list should-fix', overseer.REVIEW_PROMPT)
        self.assertIn('APPROVE after N must-fix', overseer.REVIEW_PROMPT)


class DriveLoopWakeAndLimitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name).resolve()
        self.lane = self.d / 'job'; self.lane.mkdir()
        self.args_log = self.d / 'sleepsafe.args'
        self.stub = self.d / 'stub-sleepsafe.sh'
        self.stub.write_text(
            '#!/bin/bash\n'
            f'printf "%s\\n" "$*" >> "{self.args_log}"\n'
            'while [[ $1 != -- && $# -gt 0 ]]; do shift; done\n'
            'shift\n'
            'exec "$@"\n'
        )
        self.stub.chmod(self.stub.stat().st_mode | stat.S_IXUSR)

    def test_once_passes_no_restart_on_wake_and_caps_124_retries(self):
        env = {**os.environ, 'SLEEPSAFE': str(self.stub), 'DRIVE_LOOP_ONCE_LIMIT_RETRIES': '2'}
        # Return exit 124 (awake-time limit) every time; --once must stop after 2 tries instead of looping forever.
        proc = subprocess.run(
            ['/bin/bash', str(HERE / 'drive-loop.sh'), '--once', str(self.lane), 'test-job', '60', '--',
             '/bin/bash', '-c', 'exit 124'],
            env=env, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(proc.returncode, 124)
        self.assertTrue((self.lane / 'DRIVER-FAILED.md').is_file())
        lines = self.args_log.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all('--no-restart-on-wake' in l for l in lines))


class ReportHealthTest(unittest.TestCase):
    def test_health_notes_detect_red_main_check_and_unused_approve(self):
        lk = load_keeper()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'repo' / 'state').mkdir(parents=True)
            (root / 'repo' / 'state' / 'main-check.json').write_text(json.dumps({
                'status': 'red', 'head': '123456789abc', 'blocking_items': 3
            }))
            lane = root / 'camp' / 'lane-a'; lane.mkdir(parents=True)
            rev = lane / 'REVIEW.md'
            rev.write_text('## Verdict\nAPPROVE\n')
            old = time.time() - 3600
            os.utime(rev, (old, old))
            (root / 'state').mkdir()
            cfg = root / 'c.json'
            cfg.write_text(json.dumps({
                'repo': str(root / 'repo'),
                'campaigns': [str(root / 'camp')],
                'state': str(root / 'state'),
            }))
            K = lk.Keeper(cfg)
            notes = report.health_notes(K)
            self.assertTrue(any('main-check: red' in n for n in notes))
            self.assertTrue(any('unused APPROVE: lane-a' in n for n in notes))


if __name__ == '__main__':
    unittest.main()
