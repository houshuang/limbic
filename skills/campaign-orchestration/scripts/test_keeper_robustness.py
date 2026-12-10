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

    def test_state_field_decides_release(self):
        """thin_lane release writes "state": "ready" and no "released" flag (lane_state.py)."""
        reg = self.setup_repo()
        for f in reg.glob('*.json'):
            f.unlink()
        rows = {
            'ready': {'state': 'ready'},
            'working': {'state': 'working'},
            'held': {'state': 'held'},
            'reopened': {'state': 'working', 'released': True},
        }
        for name, row in rows.items():
            f = reg / f'{name}.json'
            f.write_text(json.dumps({'lane': name, 'branch': 'sh/waiting', 'shared_root': str(self.K.repo), **row}))
            os.utime(f, (self.t - 7 * 3600, self.t - 7 * 3600))
        self.K.released_unintegrated()
        self.assertEqual([e['name'] for e in self.K.st['events'].values()], ['ready'])

    def test_young_release_is_not_reported(self):
        reg = self.setup_repo()
        os.utime(reg / 'waiting.json', (self.t - 3600, self.t - 3600))
        self.K.released_unintegrated()
        self.assertFalse(self.K.st['events'])


class CoordinatorHoldTest(unittest.TestCase):
    setUp = base.RetireTest.setUp

    def campaign(self):
        C = self.tmp / 'campaign'; C.mkdir()
        self.K.cfg['campaigns'] = [str(C)]
        d = C / 'waiting'; d.mkdir()
        (d / 'driver.pid').write_text('99999999')
        return C, d

    def start(self):
        # Dry mode records an admitted start but never launches a model.
        self.K.dry = True
        with mock.patch.object(self.K, 'coordinator_live', return_value=None):
            self.K.maybe_start_coordinator()
        return self.K.st['coordinator'].get('starts', 0)

    def test_integration_events_stay_pending_until_executor_lease_released(self):
        C, d = self.campaign()
        self.K.set_lease(d.name, 60)
        for kind in ('READY', 'DONE', 'RELEASED-UNINTEGRATED'):
            self.K.event(d, kind, 'ready for integration')
        events = dict(self.K.st['events'])
        lines = (self.K.k / 'EVENTS').read_text()
        self.assertEqual(self.start(), 0)
        self.assertEqual(self.K.st['events'], events)
        self.assertEqual((self.K.k / 'EVENTS').read_text(), lines)
        self.K.release_lease()
        self.assertEqual(self.start(), 1)

    def test_independent_failure_starts_even_with_executor_lease(self):
        C, d = self.campaign()
        self.K.set_lease(d.name, 60)
        self.K.event(d, 'READY', 'ready')
        self.K.event(d, 'DRIVER-FAILED', 'reader needs repair')
        self.assertEqual(self.start(), 1)

    def test_expired_executor_lease_does_not_hold_start(self):
        C, d = self.campaign()
        (self.K.k / 'LEASE').write_text(json.dumps({'owner': d.name, 'until': self.t - 1}))
        self.K.event(d, 'READY', 'ready')
        self.assertEqual(self.start(), 1)

    def test_only_gate_waits_hold_idle_events_until_work_is_available(self):
        C, d = self.campaign()
        q = self.tmp / 'QUEUE.md'
        q.write_text('- [ ] **Tooling after housekeeping lands:** repair keeper\n')
        self.K.cfg['capacity'] = {'queue': str(q)}
        (d / 'HANDOFF.md').write_text('Blocked on housekeeping; waits on its gate before continuing.')
        self.K.event(d, 'HANDOFF-IDLE', 'continuation required')
        self.K.event(q.parent, 'IDLE-CAPACITY', 'one open queue item')
        lines = (self.K.k / 'EVENTS').read_text()
        self.assertEqual(self.start(), 0)
        self.assertEqual((self.K.k / 'EVENTS').read_text(), lines)
        q.write_text('- [ ] Ready to repair keeper\n')
        self.assertEqual(self.start(), 1)

    def test_integration_and_gate_idle_holds_compose_without_clearing_events(self):
        C, d = self.campaign()
        q = self.tmp / 'QUEUE.md'; q.write_text('- [ ] After the gate: tooling\n')
        self.K.cfg['capacity'] = {'queue': str(q)}
        (d / 'HANDOFF.md').write_text('waits on the gate')
        self.K.set_lease(d.name, 60)
        self.K.event(d, 'READY', 'checkpoint awaiting integration')
        self.K.event(d, 'HANDOFF-IDLE', 'wait for gate')
        self.K.event(q.parent, 'IDLE-CAPACITY', 'one open item')
        self.assertEqual(self.start(), 0)
        self.assertEqual(len(self.K.st['events']), 3)
        self.K.release_lease()
        self.assertEqual(self.start(), 1)

    def test_unchanged_waiting_queue_releases_when_lane_handoff_changes(self):
        C, d = self.campaign()
        q = self.tmp / 'QUEUE.md'; q.write_text('- [ ] After the gate: tooling\n')
        self.K.cfg['capacity'] = {'queue': str(q)}
        (d / 'HANDOFF.md').write_text('waits on the gate')
        self.K.event(d, 'HANDOFF-IDLE', 'waiting')
        self.assertEqual(self.start(), 0)
        (d / 'HANDOFF.md').write_text('Gate passed; continue the implementation.')
        self.assertEqual(self.start(), 1)

    def test_gate_wait_does_not_hide_a_failure(self):
        C, d = self.campaign()
        q = self.tmp / 'QUEUE.md'; q.write_text('- [ ] After the gate: tooling\n')
        self.K.cfg['capacity'] = {'queue': str(q)}
        (d / 'HANDOFF.md').write_text('waits on the gate')
        self.K.event(d, 'HANDOFF-IDLE', 'waiting')
        self.K.event(d, 'JOB-FAILED', 'unexpected exit')
        self.assertEqual(self.start(), 1)


class LeaseExitTest(unittest.TestCase):
    setUp = base.RetireTest.setUp

    def cli(self, *args):
        return subprocess.run([base.sys.executable, lk.__file__, 'lease', '--config', str(self.K.cfg_path), *args],
                              capture_output=True, text=True, timeout=10)

    def test_invalid_arguments_exit_two_without_changing_busy_lease_or_waiters(self):
        self.K.set_lease('holder', 60)
        before = (self.K.k / 'LEASE').read_text()
        for args in ((), ('--owner',), ('--owner', 'x', '--minutes'),
                     ('--owner', 'x', '--minutes', 'bad'), ('--owner', 'x', '--minutes', 'nan'),
                     ('--owner', 'x', '--minutes', 'inf'), ('--owner', 'x', '--minutes', '0'),
                     ('--owner', 'x', '--minutes', '61'), ('--wat',)):
            with self.subTest(args=args):
                r = self.cli(*args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn('Traceback', r.stderr)
                self.assertEqual((self.K.k / 'LEASE').read_text(), before)
                self.assertEqual(self.K.lease_waiters(), [])

    def test_release_hold_and_queue_refusals_exit_three(self):
        self.K.set_release_hold(['release'], 10)
        self.assertEqual(self.cli('--owner', 'worker', '--minutes', '10').returncode, 3)
        self.K.clear_release_hold()
        self.K.set_lease('holder', 10)
        self.assertEqual(self.cli('--owner', 'first', '--minutes', '10').returncode, 3)
        self.K.release_lease()
        self.assertEqual(self.cli('--owner', 'second', '--minutes', '10').returncode, 3)

    def test_busy_exits_three_and_release_allows_success(self):
        self.K.set_lease('holder', 60)
        r = self.cli('--owner', 'worker', '--minutes', '10')
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn('holder', r.stderr)
        self.assertEqual(self.cli('--release', '--owner', 'holder').returncode, 0)
        self.assertEqual(self.cli('--owner', 'worker', '--minutes', '10').returncode, 0)


if __name__ == '__main__':
    unittest.main()
