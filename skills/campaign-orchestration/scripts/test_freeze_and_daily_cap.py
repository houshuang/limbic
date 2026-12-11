"""Regression tests for Dec 4 2026 keeper safeguards: max_starts_per_day, FREEZE captain mode, and RELEASE-HOLD capacity suppression."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import report  # noqa: E402


def load_keeper():
    spec = importlib.util.spec_from_file_location('lane_keeper_mod_20261204', HERE / 'lane-keeper.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class KeeperDailyCapAndFreezeTest(unittest.TestCase):
    def setUp(self):
        self.lk = load_keeper()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'repo').mkdir()
        (self.root / 'state').mkdir()
        (self.root / 'camp').mkdir()
        self.q = self.root / 'state' / 'QUEUE.md'
        self.q.write_text('- [ ] open work item\n')
        self.cfg = self.root / 'c.json'
        self.cfg.write_text(json.dumps({
            'repo': str(self.root / 'repo'),
            'campaigns': [str(self.root / 'camp')],
            'state': str(self.root / 'state'),
            'coordinator': {
                'max_starts_per_day': 2,
                'max_starts_per_hour': 10,
                'min_gap_minutes': 0,
            },
            'capacity': {
                'queue': str(self.q),
                'target_lanes': 2,
                'every_minutes': 0,
            },
        }))

    def test_max_starts_per_day_blocks_excess_coordinator_starts(self):
        K = self.lk.Keeper(self.cfg)
        K.dry = True
        with mock.patch.object(K, 'coordinator_live', return_value=None):
            for i in range(3):
                K.st['events'][f'ev-{i}'] = {
                    'kind': 'DONE', 'lane': str(self.root / 'camp' / f'l{i}'),
                    'name': f'l{i}', 'detail': 'done', 't': 1000 + i,
                }
                K.maybe_start_coordinator()
                K.st['events'].pop(f'ev-{i}', None)
        self.assertEqual(K.st['coordinator']['starts'], 2)
        rate_events = [e for e in K.st['events'].values() if e['kind'] == 'COORDINATOR-RATE-LIMIT']
        self.assertEqual(len(rate_events), 1)
        self.assertIn('daily budget', rate_events[0]['detail'])

        # Resets on a new calendar day
        K.st['coordinator']['day'] = '2020-01-01'
        K.st['events']['ev-next'] = {
            'kind': 'DONE', 'lane': str(self.root / 'camp' / 'lnext'),
            'name': 'lnext', 'detail': 'done', 't': 2000,
        }
        with mock.patch.object(K, 'coordinator_live', return_value=None):
            K.maybe_start_coordinator()
        self.assertEqual(K.st['coordinator']['starts'], 1)

    def test_freeze_suppresses_capacity_and_coordinator_starts(self):
        K = self.lk.Keeper(self.cfg)
        K.dry = True
        K.set_freeze('skard-e3', 120, 'release 23')
        F = K.freeze_state()
        self.assertIsNotNone(F)
        self.assertEqual(F['owner'], 'skard-e3')

        # capacity_event emits informational CAPACITY-HELD, not IDLE-CAPACITY
        K.capacity_event()
        K.capacity_event()
        self.assertEqual([e['kind'] for e in K.st['events'].values()], ['CAPACITY-HELD'])
        self.assertIn('capacity-held|freeze', K.st['events'])

        # Actionable events stay recorded, but no headless coordinator starts during freeze
        K.st['events']['done-1'] = {
            'kind': 'DONE', 'lane': str(self.root / 'camp' / 'lane1'),
            'name': 'lane1', 'detail': 'finished', 't': 1000,
        }
        with mock.patch.object(K, 'coordinator_live', return_value=None):
            K.maybe_start_coordinator()
        self.assertEqual(K.st['coordinator'].get('starts', 0), 0)

        # Report surfaces the active freeze
        S = report.collect(K)
        self.assertIn('skard-e3', S['freeze'])
        self.assertIn('freeze skard-e3', report.text(S))
        self.assertIn('freeze skard-e3', report.page(S))

        # Clearing freeze restores normal IDLE-CAPACITY and coordinator starts
        K.clear_freeze()
        self.assertIsNone(K.freeze_state())
        self.assertNotIn('capacity-held|freeze', K.st['events'])
        K.capacity_event()
        self.assertIn('capacity|queue', K.st['events'])
        with mock.patch.object(K, 'coordinator_live', return_value=None):
            K.maybe_start_coordinator()
        self.assertEqual(K.st['coordinator']['starts'], 1)

    def test_freeze_lapse_does_not_admit_coordinator_over_live_captain(self):
        # 10 Dec: the captain lease was live when its shorter freeze lapsed.
        K = self.lk.Keeper(self.cfg)
        K.set_lease('captain', 30)
        K.set_freeze('captain', 1)
        with mock.patch.object(self.lk, 'now', return_value=self.lk.now() + 120), \
                mock.patch.object(self.lk, 'alive', return_value=True):
            self.assertIsNotNone(K.freeze_state())

    def test_long_freeze_releases_stalled_captain_after_lease_and_grace(self):
        # 11 Dec: a six-hour freeze hid a failed task after the lease lapsed.
        K = self.lk.Keeper(self.cfg)
        K.set_lease('captain', 1)
        K.set_freeze('captain', 360)
        with mock.patch.object(self.lk, 'now', return_value=self.lk.now() + 7200), \
                mock.patch.object(self.lk, 'alive', return_value=True):
            self.assertIsNone(K.freeze_state())

    def test_lapsed_captain_freeze_does_not_return_after_later_activity(self):
        # 11 Dec review: unrelated main commits revived a captain's ended freeze.
        K = self.lk.Keeper(self.cfg)
        start = self.lk.now()
        with mock.patch.dict('os.environ', {'CLAUDE_CODE_SESSION_ID': 'captain-session'}):
            K.set_lease('captain', 1)
            K.set_freeze('captain', 1)
        (K.k / 'LEASE').write_text('{}')  # captain released its lease
        commit = subprocess.CompletedProcess([], 0, stdout=str(start))
        with mock.patch.object(self.lk.subprocess, 'run', return_value=commit), \
                mock.patch.object(self.lk, 'now', return_value=start + 3 * 3600):
            self.assertIsNone(K.freeze_state())
        later = start + 48 * 3600
        commit.stdout = str(later - 360)
        reg = self.root / 'registrations'; reg.mkdir()
        (reg / 'captain-session.json').write_text(json.dumps({'transcript': 'later-turns'}))
        with mock.patch.object(self.lk.subprocess, 'run', return_value=commit), \
                mock.patch.object(self.lk, 'REG', reg), \
                mock.patch.object(self.lk, 'transcript_activity', return_value=later - 60), \
                mock.patch.object(self.lk, 'now', return_value=later):
            self.assertIsNone(K.freeze_state())
            # A deliberately new freeze remains available after the old one ends.
            K.set_freeze('new-captain', 30)
            self.assertEqual(K.freeze_state()['owner'], 'new-captain')

    def test_captain_recent_turn_extends_grace_after_lease_lapses(self):
        K = self.lk.Keeper(self.cfg)
        with mock.patch.dict('os.environ', {'CLAUDE_CODE_SESSION_ID': 'captain-session'}):
            K.set_lease('captain', 1)
            K.set_freeze('captain', 360)
        reg = self.root / 'registrations'; reg.mkdir()
        future = self.lk.now() + 7200
        transcript = self.root / 'captain.jsonl'
        transcript.write_text(json.dumps({'type': 'assistant', 'timestamp':
            self.lk.dt.datetime.fromtimestamp(future - 60, self.lk.dt.timezone.utc).isoformat(),
            'message': {'content': []}}) + '\n')
        (reg / 'captain-session.json').write_text(json.dumps({'transcript': str(transcript)}))
        with mock.patch.object(self.lk, 'REG', reg), \
                mock.patch.object(self.lk, 'now', return_value=future):
            self.assertIsNotNone(K.freeze_state())

    def test_other_lease_does_not_extend_freeze_and_explicit_hold_stays_timed(self):
        K = self.lk.Keeper(self.cfg)
        K.set_freeze('explicit-maintenance', 360)
        K.set_lease('other', 30)
        with mock.patch.object(self.lk, 'now', return_value=self.lk.now() + 7200):
            self.assertIsNotNone(K.freeze_state())
        K.set_freeze('short', 1)
        with mock.patch.object(self.lk, 'now', return_value=self.lk.now() + 120):
            self.assertIsNone(K.freeze_state())

    def test_freeze_expiry_and_validation(self):
        K = self.lk.Keeper(self.cfg)
        with self.assertRaises(ValueError):
            K.set_freeze('', 60)
        with self.assertRaises(ValueError):
            K.set_freeze('skard-e3', 0)
        with self.assertRaises(ValueError):
            K.set_freeze('skard-e3', 1500)
        K.set_freeze('skard-e3', 1, 'short')
        with mock.patch.object(self.lk, 'now', return_value=self.lk.now() + 120):
            self.assertIsNone(K.freeze_state())
        (K.k / 'FREEZE').write_text('{"owner": 123}')
        self.assertIsNone(K.freeze_state())

    def test_release_hold_suppresses_idle_capacity(self):
        K = self.lk.Keeper(self.cfg)
        K.dry = True
        K.set_release_hold(['skard-e3', 'release-ship'], 60, 'release 23')
        K.capacity_event()
        self.assertEqual([e['kind'] for e in K.st['events'].values()], ['CAPACITY-HELD'])
        self.assertIn('capacity-held|release-hold', K.st['events'])

        K.clear_release_hold()
        K.capacity_event()
        self.assertNotIn('capacity-held|release-hold', K.st['events'])
        self.assertIn('capacity|queue', K.st['events'])

    def test_freeze_cli_roundtrip(self):
        script = str(HERE / 'lane-keeper.py')
        r1 = subprocess.run(
            ['/usr/bin/python3', script, 'freeze', '--config', str(self.cfg),
             '--owner', 'skard-e3', '--minutes', '90', '--note', 'release 23'],
            capture_output=True, text=True, check=True,
        )
        r2 = subprocess.run(
            ['/usr/bin/python3', script, 'freeze', '--config', str(self.cfg)],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('skard-e3', r2.stdout)
        self.assertIn('release 23', r2.stdout)
        r3 = subprocess.run(
            ['/usr/bin/python3', script, 'status', '--config', str(self.cfg)],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('freeze: skard-e3', r3.stdout)
        subprocess.run(
            ['/usr/bin/python3', script, 'freeze', '--config', str(self.cfg), '--clear'],
            capture_output=True, text=True, check=True,
        )
        r4 = subprocess.run(
            ['/usr/bin/python3', script, 'freeze', '--config', str(self.cfg)],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('no freeze', r4.stdout)


if __name__ == '__main__':
    unittest.main()
