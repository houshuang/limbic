"""Keeper fixes of 20 Nov: relaunch back-off for self-refusing lanes, STOP in job folders, released lanes left
unintegrated."""
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest import mock

import test_lane_keeper as base
lk = base.lk


class RelaunchBackoffTest(unittest.TestCase):
    setUp = base.RetireTest.setUp

    def lane(self):
        os.environ['LANE_REGISTRY_DIR'] = str(self.tmp / 'no-registry')
        C = self.tmp / 'campaign'; C.mkdir(exist_ok=True)
        d = C / 'lane'; d.mkdir(exist_ok=True)
        (d / 'pid').write_text('99999999')
        return C, d

    def session(self, d, start, lived, handoff='waits: lane floor 88% refuses'):
        """A finished session that started at `start`, lived `lived` s and wrote `handoff`."""
        (d / 'session-at').write_text(str(start))
        log = d / 'codex.log'; log.write_text(f'session {start}\n'); os.utime(log, (start + lived, start + lived))
        (d / 'HANDOFF.md').write_text(handoff)
        (d / 'fresh-at').unlink(missing_ok=True)   # started by a coordinator, not the keeper's own SHORT-SESSION rule

    def launch(self, C, d, at):
        with mock.patch.object(lk, 'now', return_value=at), mock.patch.object(lk, 'launch_environment'), \
                mock.patch.object(self.K, 'run') as run:
            result = self.K.launch(C, d, 'fixture')
        return result, run.called

    def kinds(self):
        return [e['kind'] for e in self.K.st['events'].values()]

    def test_two_short_unchanged_sessions_hold_then_back_off_doubling(self):
        C, d = self.lane(); t = self.t
        self.session(d, t, 600, 'progress written by a long session')
        self.assertEqual(self.launch(C, d, t + 610), (True, True))
        self.session(d, t + 700, 88)
        self.assertEqual(self.launch(C, d, t + 800), (True, True))   # a new handoff: its writer counts as progress
        self.session(d, t + 900, 88)
        self.assertEqual(self.launch(C, d, t + 1000), (True, True))   # one short repeat
        self.session(d, t + 1100, 88)
        self.assertEqual(self.launch(C, d, t + 1200), ('held', False))   # two in a row
        self.assertEqual(self.kinds().count('RELAUNCH-HELD'), 1)
        self.assertEqual(self.launch(C, d, t + 1300), ('held', False))
        self.assertEqual(self.kinds().count('RELAUNCH-HELD'), 1)   # one event per wait
        self.assertEqual(self.launch(C, d, t + 1188 + 901), (True, True))   # 15 min after the last session ended
        self.session(d, t + 2100, 88)
        self.assertEqual(self.launch(C, d, t + 2188 + 1700), ('held', False))   # now 30 min
        self.assertEqual(self.launch(C, d, t + 2188 + 1801), (True, True))

    def test_changed_handoff_releases_the_hold(self):
        C, d = self.lane(); t = self.t
        self.session(d, t, 600, 'first')
        self.launch(C, d, t + 610)
        for k in range(2):
            self.session(d, t + 700 + 100 * k, 60, 'first')
            self.launch(C, d, t + 790 + 100 * k)
        self.assertEqual(self.launch(C, d, t + 900), ('held', False))
        (d / 'HANDOFF.md').write_text('something new')
        (d / 'fresh-at').unlink(missing_ok=True)   # else the keeper's own one-short-session rule answers first
        self.assertEqual(self.launch(C, d, t + 910), (True, True))

    def test_handoff_idle_is_not_raised_while_held(self):
        C, d = self.lane(); t = self.t
        self.session(d, t, 600, 'same')
        self.launch(C, d, t + 610)
        for k in range(2):
            self.session(d, t + 700 + 100 * k, 60, 'same')
            self.launch(C, d, t + 790 + 100 * k)
        with mock.patch.object(lk, 'now', return_value=t + 900), mock.patch.object(lk, 'launch_environment'), \
                mock.patch.object(self.K, 'run') as run, mock.patch.object(lk, 'alive', return_value=False):
            self.K.tend(C, d)
        run.assert_not_called()
        self.assertNotIn('HANDOFF-IDLE', self.kinds())

    def test_engine_use_dropping_releases_the_hold(self):
        C, d = self.lane(); t = self.t
        self.K.gates = {'codex': (True, 'codex 88% used of a 95% line')}
        self.session(d, t, 600, 'same')
        self.launch(C, d, t + 610)
        for k in range(2):
            self.session(d, t + 700 + 100 * k, 60, 'same')
            self.launch(C, d, t + 790 + 100 * k)
        self.assertEqual(self.launch(C, d, t + 900), ('held', False))
        self.K.gates = {'codex': (True, 'codex 3% used of a 20% line')}
        (d / 'fresh-at').unlink(missing_ok=True)
        self.assertEqual(self.launch(C, d, t + 910), (True, True))

    def test_job_stop_newer_than_handoff_prevents_relaunch(self):
        C, d = self.lane(); t = self.t
        self.session(d, t, 600, 'continue')
        os.utime(d / 'HANDOFF.md', (t + 600, t + 600))
        job = d / 'jobs/read'; job.mkdir(parents=True)
        (job / 'STOP').write_text('parked until the reset'); os.utime(job / 'STOP', (t + 650, t + 650))
        self.assertEqual(self.launch(C, d, t + 700), ('held', False))
        # A worker that stopped its own job and then handed off still continues.
        os.utime(d / 'HANDOFF.md', (t + 660, t + 660))
        self.assertEqual(self.launch(C, d, t + 710), (True, True))

    def test_stopped_job_drive_loop_is_not_restarted(self):
        C, d = self.lane()
        job = d / 'job'; job.mkdir()
        (job / 'driver.pid').write_text('99999999')
        (job / 'driver.cmd').write_text(json.dumps({'cwd': str(self.tmp), 'args': ['--once', str(job), 'n', '60', '--', 'true']}))
        (job / 'STOP').write_text('stop')
        with mock.patch.object(self.K, 'run') as run:
            self.assertFalse(self.K.tend_driver(C, d, job))
        run.assert_not_called()


class ReleasedUnintegratedTest(unittest.TestCase):
    setUp = base.RetireTest.setUp

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.K.repo), *args], check=True, capture_output=True, text=True).stdout.strip()

    def setup_repo(self):
        repo = self.K.repo
        self.git('init', '-q', '-b', 'main')
        self.git('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-q', '--allow-empty', '-m', 'base')
        self.git('branch', 'sh/done')
        self.git('checkout', '-q', '-b', 'sh/waiting')
        self.git('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-q', '--allow-empty', '-m', 'lane work')
        self.git('checkout', '-q', 'main')
        reg = self.tmp / 'lanes'; reg.mkdir()
        os.environ['LANE_REGISTRY_DIR'] = str(reg)
        rows = {
            'waiting': {'branch': 'sh/waiting', 'released': True, 'shared_root': str(repo)},
            'done': {'branch': 'sh/done', 'released': True, 'shared_root': str(repo)},
            'bundled': {'branch': 'sh/waiting', 'released': True, 'shared_root': str(repo), 'integrated_commit': 'abc'},
            'owned': {'branch': 'sh/waiting', 'released': False, 'shared_root': str(repo)},
            'other-repo': {'branch': 'sh/waiting', 'released': True, 'shared_root': '/elsewhere'},
        }
        for name, row in rows.items():
            f = reg / f'{name}.json'; f.write_text(json.dumps({'lane': name, **row}))
            os.utime(f, (self.t - 7 * 3600, self.t - 7 * 3600))
        (reg / 'list.json').write_text('[]')
        (reg / 'broken.json').write_text('{')
        return reg

    def test_reports_released_lane_not_on_main_once_per_head(self):
        reg = self.setup_repo()
        self.K.released_unintegrated()
        events = [e for e in self.K.st['events'].values() if e['kind'] == 'RELEASED-UNINTEGRATED']
        self.assertEqual([e['name'] for e in events], ['waiting'])
        self.K.st['events'].clear()   # an ack
        self.K.st['released_checked'] = {}
        self.K.released_unintegrated()
        self.assertFalse(self.K.st['events'])   # same head: reported once
        self.git('branch', '-f', 'sh/waiting', 'main')
        self.git('checkout', '-q', 'sh/waiting')
        self.git('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-q', '--allow-empty', '-m', 'more work')
        self.git('checkout', '-q', 'main')
        self.K.st['released_checked'] = {}
        self.K.released_unintegrated()
        self.assertEqual([e['name'] for e in self.K.st['events'].values()], ['waiting'])

    def test_young_release_is_not_reported(self):
        reg = self.setup_repo()
        os.utime(reg / 'waiting.json', (self.t - 3600, self.t - 3600))
        self.K.released_unintegrated()
        self.assertFalse(self.K.st['events'])


if __name__ == '__main__':
    unittest.main()
