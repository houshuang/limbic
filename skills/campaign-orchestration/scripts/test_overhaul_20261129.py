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

    def test_merged_and_old_reviews_ignored_and_review_globs_scanned(self):
        old_lane = self.d / 'camp' / 'old-lane'; old_lane.mkdir(parents=True)
        rev_old = old_lane / 'REVIEW.md'; rev_old.write_text('APPROVE\n')
        t_old = time.time() - 72 * 3600
        os.utime(rev_old, (t_old, t_old))
        merged_lane = self.d / 'camp' / 'merged-lane'; merged_lane.mkdir(parents=True)
        rev_m = merged_lane / 'REVIEW.md'; rev_m.write_text('APPROVE\n')
        t_rev = time.time() - 3600
        os.utime(rev_m, (t_rev, t_rev))
        (merged_lane / 'MERGED.md').write_text('merged\n')
        glob_lane = self.d / 'extra' / 'lanes' / 'lane-x'; glob_lane.mkdir(parents=True)
        (glob_lane / 'REVIEW-REQUEST.md').write_text('req\n')
        rev_g = glob_lane / 'REVIEW.md'; rev_g.write_text('APPROVE\n')
        os.utime(rev_g, (t_rev, t_rev))
        cfg_data = json.loads(self.cfg.read_text())
        cfg_data['campaigns'] = [str(self.d / 'camp')]
        cfg_data['overseer']['review_globs'] = [str(self.d / 'extra' / 'lanes' / '*' / 'REVIEW-REQUEST.md')]
        self.cfg.write_text(json.dumps(cfg_data))
        anomalies = overseer.detect_anomalies(cfg_data, cfg_data['overseer'])
        joined = '\n'.join(anomalies)
        self.assertNotIn('old-lane', joined)
        self.assertNotIn('merged-lane', joined)
        self.assertIn('lane-x', joined)

    def test_unchanged_anomalies_dedupe_and_new_main_check_bypasses_coordinator_skip(self):
        (self.d / 'repo' / 'state').mkdir(parents=True, exist_ok=True)
        (self.d / 'repo' / 'state' / 'main-check.json').write_text(
            json.dumps({'status': 'red', 'head': 'deadbeef1234', 'blocking_items': 2})
        )
        # Active lease would normally skip overseer, but a NEW red main-check must get through.
        (self.d / 'state' / 'keeper' / 'LEASE').write_text(json.dumps({'owner': 'coord', 'until': time.time() + 600}))
        (self.d / 'ov').mkdir(parents=True, exist_ok=True)
        (self.d / 'ov' / 'last.json').write_text(json.dumps({'t': time.time() - 600, 'exit': 0, 'anomaly_sigs': []}))
        cfg_data = json.loads(self.cfg.read_text())
        cfg_data['overseer']['read_only'] = True
        self.cfg.write_text(json.dumps(cfg_data))
        runs = []
        with mock.patch.object(overseer, 'budget_ok', return_value=(True, 'claude: OK')), \
             mock.patch.object(overseer.subprocess, 'run', side_effect=lambda *a, **kw: (runs.append(a[0][2]), mock.Mock(returncode=0))[1]):
            overseer.run(self.cfg)
        self.assertEqual(len(runs), 1)
        self.assertIn('STRICTLY READ-ONLY AUDIT', runs[0])
        # Second tick with the exact same red main-check (even with lease removed) must dedupe inside quiet interval.
        (self.d / 'state' / 'keeper' / 'LEASE').unlink()
        with mock.patch.object(overseer, 'budget_ok', return_value=(True, 'claude: OK')), \
             mock.patch.object(overseer.subprocess, 'run', side_effect=AssertionError('must dedupe unchanged anomaly')):
            overseer.run(self.cfg)

    def test_stale_coordinator_pid_does_not_mask_overseer(self):
        pid_file = self.d / 'state' / 'keeper' / 'coordinator.pid'
        pid_file.write_text(f'{os.getpid()}\n')
        old = time.time() - 7200  # 2h > 90m default max age
        os.utime(pid_file, (old, old))
        cfg_data = json.loads(self.cfg.read_text())
        self.assertIsNone(overseer.coordinator_active(cfg_data, cfg_data['overseer']))


class CapacityLifecycleTest(unittest.TestCase):
    def test_capacity_held_clears_when_room_returns_and_re_emits(self):
        lk = load_keeper()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'repo').mkdir()
            (root / 'state').mkdir()
            q = root / 'state' / 'QUEUE.md'; q.write_text('- [ ] item one\n')
            lim = root / 'state' / 'limits.json'
            lim.write_text(json.dumps({'disk_free_gib': 30, 'lane_disk_free_gib': 15, 'memory_pressure_max': 2}))
            cfg = root / 'c.json'
            cfg.write_text(json.dumps({
                'repo': str(root / 'repo'), 'campaigns': [], 'state': str(root / 'state'),
                'capacity': {'queue': str(q), 'target_lanes': 4, 'every_minutes': 30,
                             'limits_file': str(lim), 'limits_tier': 'lane'}
            }))
            K = lk.Keeper(cfg)
            with mock.patch.object(limits, 'room', return_value=(False, '10 GiB free (need 15), memory pressure 1 (max 2)')):
                K.capacity_event()
            self.assertIn('capacity-held|limits', K.st['events'])
            # Room returns -> hold event must be removed from st['events'] and IDLE-CAPACITY emitted.
            with mock.patch.object(limits, 'room', return_value=(True, '25 GiB free (need 15), memory pressure 1 (max 2)')):
                K.capacity_event()
            self.assertNotIn('capacity-held|limits', K.st['events'])
            self.assertIn('capacity|queue', K.st['events'])
            # Disk drops again -> capacity-held|limits must re-emit cleanly.
            with mock.patch.object(limits, 'room', return_value=(False, '10 GiB free (need 15), memory pressure 1 (max 2)')):
                K.capacity_event()
            self.assertIn('capacity-held|limits', K.st['events'])

    def test_acked_recurring_capacity_event_does_not_trigger_coordinator_stuck(self):
        lk = load_keeper()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'repo').mkdir()
            (root / 'state').mkdir()
            q = root / 'state' / 'QUEUE.md'; q.write_text('- [ ] item one\n')
            cfg = root / 'c.json'
            cfg.write_text(json.dumps({
                'repo': str(root / 'repo'), 'campaigns': [], 'state': str(root / 'state'),
                'coordinator': {'engine': 'claude', 'model': 'sonnet', 'min_gap_minutes': 0, 'max_starts_per_hour': 10},
                'capacity': {'queue': str(q), 'target_lanes': 4, 'every_minutes': 0}
            }))
            K = lk.Keeper(cfg, dry=True)
            t = 1_800_000_000.0
            for i in range(4):
                t += 100
                with mock.patch.object(lk, 'now', return_value=t):
                    K.capacity_event()
                    self.assertIn('capacity|queue', K.st['events'])
                    K.maybe_start_coordinator()
                    self.assertFalse((K.k / 'COORDINATOR-STUCK.md').exists(), f'false stuck on round {i+1}')
                    # Simulate coordinator acking the queue dir and keeper clearing the event.
                    handled = root / 'state' / 'HANDLED'
                    handled.write_text('acked\n')
                    os.utime(handled, (t + 1, t + 1))
                    K.clear_events({})
                    self.assertNotIn('capacity|queue', K.st['events'])
            # Now leave the SAME unacked event pending across 2 starts -> MUST trigger COORDINATOR-STUCK on round 3.
            t += 100
            with mock.patch.object(lk, 'now', return_value=t):
                K.capacity_event()
                K.maybe_start_coordinator()
            with mock.patch.object(lk, 'now', return_value=t + 10):
                K.maybe_start_coordinator()
            with mock.patch.object(lk, 'now', return_value=t + 20):
                K.maybe_start_coordinator()
            self.assertTrue((K.k / 'COORDINATOR-STUCK.md').exists())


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
