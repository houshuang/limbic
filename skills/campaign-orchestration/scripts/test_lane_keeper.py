"""Run: python3 skills/campaign-orchestration/scripts/test_lane_keeper.py"""
import sys
import contextlib, shlex
import datetime as dt
import importlib.util, io, json, os, re, signal, subprocess, tempfile, time, unittest
from unittest import mock
from pathlib import Path

spec = importlib.util.spec_from_file_location('lane_keeper', Path(__file__).with_name('lane-keeper.py'))
lk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lk)
hook_spec = importlib.util.spec_from_file_location('coordinator_hook', Path(__file__).with_name('coordinator-hook.py'))
hook = importlib.util.module_from_spec(hook_spec)
hook_spec.loader.exec_module(hook)


def touch(p, t):
    p.touch(); os.utime(p, (t, t))


class RetireTest(unittest.TestCase):
    def setUp(self):
        env_patch = mock.patch.dict(os.environ)
        env_patch.start(); self.addCleanup(env_patch.stop)
        for var in ('CLAUDE_CODE_SESSION_ID', 'CLAUDE_SESSION_ID'):
            os.environ.pop(var, None)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        (self.tmp / 'repo').mkdir()
        cfg = self.tmp / 'coordinator.json'
        cfg.write_text(json.dumps({'repo': str(self.tmp / 'repo'), 'campaigns': [], 'state': str(self.tmp / 'state')}))
        saved = lk.REG
        self.addCleanup(setattr, lk, 'REG', saved)
        lk.REG = self.tmp / 'reg'
        lk.REG.mkdir()
        self.K = lk.Keeper(cfg)
        self.t = time.time()

    def register(self, sid, reg_t, transcript_t):
        tr = self.tmp / f'{sid}.jsonl'
        tr.write_text(json.dumps({'type': 'assistant', 'timestamp': self.iso(transcript_t),
                                  'message': {'content': []}}) + '\n')
        os.utime(tr, (transcript_t, transcript_t))
        f = lk.REG / f'{sid}.json'
        f.write_text(json.dumps({'repo': str(self.K.repo), 'transcript': str(tr)}))
        os.utime(f, (reg_t, reg_t))
        return f

    @staticmethod
    def iso(t):
        return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()

    def retire_at(self, t, sid=None):
        self.K.retire(sid)
        os.utime(self.K.k / 'retired', (t, t))

    def test_retire_ignores_older_heartbeat_and_registry(self):
        touch(self.K.k / 'watch.heartbeat', self.t - 20)
        self.register('old', self.t - 3000, self.t - 10)
        self.assertIsNotNone(self.K.coordinator_live())
        self.retire_at(self.t - 15)
        self.assertIsNone(self.K.coordinator_live())

    def test_retire_with_session_removes_registry(self):
        f = self.register('abc-1', self.t - 3000, self.t)
        self.K.retire('abc-1')
        self.assertFalse(f.exists())
        self.assertIsNone(self.K.coordinator_live())

    def test_retire_releases_the_retiring_sessions_own_lease(self):
        # 18 Nov 2026: cb7ccee9 retired at 17:27 holding `coordinator-cb7ccee9` to 18:11; the lease
        # counted as a live coordinator, so a green main and an approved lane sat unhandled.
        self.K.set_lease('coordinator-cb7ccee9', 45)
        self.K.retire('cb7ccee9-a251-42ab-a5fc-f21c0dc8066a')
        self.assertIsNone(self.K.lease())
        self.assertIsNone(self.K.coordinator_live())

    def test_retire_keeps_a_lease_held_by_someone_else(self):
        self.K.set_lease('coordinator-11111111', 45)
        self.K.retire('cb7ccee9-a251-42ab-a5fc-f21c0dc8066a')
        self.assertEqual(self.K.lease()['owner'], 'coordinator-11111111')

    def test_newer_signals_count_after_retire(self):
        self.retire_at(self.t - 100)
        touch(self.K.k / 'watch.heartbeat', self.t - 5)
        self.assertEqual(self.K.coordinator_live(), 'watch heartbeat')
        os.unlink(self.K.k / 'watch.heartbeat')
        self.register('new', self.t - 50, self.t - 5)
        self.assertEqual(self.K.coordinator_live(), 'session new active')

    def test_retire_does_not_bypass_min_gap(self):
        self.K.dry = True
        self.K.st['events'] = {'k': {'lane': '/x', 'name': 'x', 'kind': 'READY', 'detail': 'd', 't': self.t}}
        self.K.st['coordinator'] = {'last': self.t - 60, 'day': time.strftime('%F'), 'starts': 1}
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 1)   # within min gap
        self.retire_at(self.t - 30)
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 1)   # a two-minute coordinator does not earn an immediate successor
        self.K.st['coordinator']['last'] = self.t - 601
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 2)

    def test_informational_events_never_start_a_coordinator(self):
        # 1 Nov 2026 00:01–02:32: a successor every ~2 min, each only acknowledging HEAVY-WAIT, used all 48 daily starts
        self.K.dry = True
        self.K.st['coordinator'] = {'last': self.t - 3600, 'day': time.strftime('%F'), 'starts': 0}
        self.K.st['events'] = {f'h{i}': {'lane': f'/l{i}', 'name': f'l{i}', 'kind': k, 'detail': 'd', 't': self.t}
                               for i, k in enumerate(['HEAVY-WAIT', 'QUIET', 'STALE-PREVIEW', 'ORPHAN', 'STOPPED-BUT-RUNNING'])}
        for _ in range(5):
            self.K.maybe_start_coordinator()
            self.K.st['coordinator']['last'] = self.t - 3600
        self.assertEqual(self.K.st['coordinator']['starts'], 0)
        self.K.st['events']['r'] = {'lane': '/r', 'name': 'r', 'kind': 'READY', 'detail': 'd', 't': self.t}
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 1)
        self.assertEqual(self.K.st['coordinator']['last_keys'], ['r'])   # stuck detection follows actionable events only

    def test_info_kinds_configurable(self):
        self.K.dry = True
        self.K.cfg['coordinator'] = {'info_kinds': []}
        self.K.st['coordinator'] = {'last': self.t - 3600, 'day': time.strftime('%F'), 'starts': 0}
        self.K.st['events'] = {'h': {'lane': '/l', 'name': 'l', 'kind': 'HEAVY-WAIT', 'detail': 'd', 't': self.t}}
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 1)

    def test_a_free_lease_goes_to_the_owner_that_waited_longest(self):
        # 23 Nov 2026: fb748-reader-link polled each minute for 90 min while quicker pollers took every free lease.
        self.assertIsNone(self.K.take_lease('importer', 20))
        self.assertEqual(self.K.take_lease('slow-lane', 60)['owner'], 'importer')
        self.assertEqual(self.K.take_lease('quick-lane', 60)['owner'], 'importer')
        self.K.release_lease()
        refused = self.K.take_lease('quick-lane', 60)
        self.assertEqual((refused['owner'], refused['reason']), ('slow-lane', 'queue'))
        self.assertIsNone(self.K.lease())
        self.assertIsNone(self.K.take_lease('slow-lane', 60))
        self.assertEqual(self.K.take_lease('quick-lane', 60)['owner'], 'slow-lane')
        self.K.release_lease()
        self.assertIsNone(self.K.take_lease('quick-lane', 60))
        self.assertEqual(self.K.lease_waiters(), [])

    def test_a_waiter_that_stopped_asking_loses_its_place(self):
        self.K.take_lease('importer', 20)
        self.K.take_lease('gone-lane', 60)
        self.K.release_lease()
        with mock.patch.object(lk, 'now', return_value=lk.now() + self.K.WAITER_TTL + 1):
            self.assertIsNone(self.K.take_lease('quick-lane', 60))

    def test_a_caller_that_asks_once_takes_no_place(self):
        # release_ship.sh without --wait-lease exits when refused; its place would block the others for WAITER_TTL.
        self.K.take_lease('importer', 20)
        self.assertEqual(self.K.take_lease('release-ship', 60, queue=False)['owner'], 'importer')
        self.assertEqual(self.K.lease_waiters(), [])
        self.K.release_lease()
        self.assertIsNone(self.K.take_lease('quick-lane', 60))

    def test_the_holder_renews_without_queueing(self):
        self.K.take_lease('importer', 20)
        self.K.take_lease('slow-lane', 60)
        self.assertIsNone(self.K.take_lease('importer', 20))
        self.assertEqual(self.K.lease()['owner'], 'importer')

    def test_a_release_hold_reserves_the_free_lease_for_its_owners(self):
        # 22–23 Nov 2026: release 20 waited eight hours for one lane while the importer and ten new lanes integrated.
        self.K.take_lease('importer', 20)
        self.K.set_release_hold(['fb748-reader-link', 'release-ship'], 240, 'release 20')
        self.assertIsNone(self.K.take_lease('importer', 20))            # the holder finishes its batch
        self.K.release_lease()
        refused = self.K.take_lease('importer', 20)
        self.assertEqual(refused['reason'], 'hold')
        self.assertEqual(self.K.take_lease('coord-tooling-4', 60)['reason'], 'hold')
        self.assertIsNone(self.K.take_lease('fb748-reader-link', 60))
        self.K.release_lease()
        self.assertIsNone(self.K.take_lease('release-ship', 60))        # excluded owners held no place in line
        self.K.release_lease(); self.K.clear_release_hold()
        self.assertIsNone(self.K.take_lease('importer', 20))

    def test_an_expired_or_malformed_release_hold_is_no_hold(self):
        self.K.set_release_hold(['release-ship'], 1)
        with mock.patch.object(lk, 'now', return_value=lk.now() + 61):
            self.assertIsNone(self.K.release_hold())
            self.assertIsNone(self.K.take_lease('importer', 20))
        (self.K.k / 'RELEASE-HOLD').write_text('{"owners": "release-ship"}')
        self.assertIsNone(self.K.release_hold())
        with self.assertRaises(ValueError):
            self.K.set_release_hold([], 60)

    def test_lease_counts_as_live_until_it_expires_or_is_released(self):
        self.assertIsNone(self.K.coordinator_live())
        self.K.set_lease('overnight-executor', 30, 'release 15')
        self.assertEqual(self.K.coordinator_live(), 'lease overnight-executor')
        self.K.dry = True
        self.K.st['coordinator'] = {'last': self.t - 3600, 'day': time.strftime('%F'), 'starts': 0}
        self.K.st['events'] = {'r': {'lane': '/r', 'name': 'r', 'kind': 'READY', 'detail': 'd', 't': self.t}}
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 0)   # the executor holds integration
        self.K.release_lease()
        self.assertIsNone(self.K.coordinator_live())
        (self.K.k / 'LEASE').write_text(json.dumps({'owner': 'old', 'until': self.t - 1}))
        self.assertIsNone(self.K.coordinator_live())

    def test_lease_named_for_a_dated_lane_is_an_executor_lease(self):
        camp = Path(tempfile.mkdtemp()); self.K.cfg['campaigns'] = [str(camp)]
        (camp / 'release-17-20261108').mkdir()
        self.K.set_lease('release-17', 60, 'release cycle')
        self.assertTrue(self.K.lease_is_executor(self.K.lease()))
        self.K.set_lease('release', 60, 'owner session')
        self.assertFalse(self.K.lease_is_executor(self.K.lease()))

    def test_lease_owned_by_a_job_script_is_an_executor_lease(self):
        # 23 Nov: a coordinator-written job leased as coord-tooling-20261123 from folder
        # tooling-integrate-20261123; the keeper took it for a live coordinator and started none for an hour.
        camp = Path(tempfile.mkdtemp()); self.K.cfg['campaigns'] = [str(camp)]
        (camp / 'tooling-integrate-20261123').mkdir()
        (camp / 'tooling-integrate-20261123' / 'run.sh').write_text('O=coord-tooling-20261123\npython3 $K lease --release --owner $O\n')
        (camp / 'lane-x' / 'land-job').mkdir(parents=True)
        (camp / 'lane-x' / 'land-job' / 'run.sh').write_text('lease --owner "land-x" --minutes 60\n')
        self.K.set_lease('coord-tooling-20261123', 60)
        self.assertTrue(self.K.lease_is_executor(self.K.lease()))
        self.assertIsNone(self.K.coordinator_live())
        self.K.set_lease('land-x', 60)
        self.assertTrue(self.K.lease_is_executor(self.K.lease()))
        self.K.set_lease('coord-tooling', 60)   # a prefix of a job owner is not that job
        self.assertFalse(self.K.lease_is_executor(self.K.lease()))
        self.K.set_lease('release', 60)         # «lease --release» in a script names no owner
        self.assertFalse(self.K.lease_is_executor(self.K.lease()))

    def test_lane_executor_lease_locks_integration_but_not_coordination(self):
        camp = Path(self.K.cfg['campaigns'][0]) if self.K.cfg.get('campaigns') else None
        if camp is None:
            camp = Path(tempfile.mkdtemp()); self.K.cfg['campaigns'] = [str(camp)]
        (camp / 'serial-executor').mkdir(parents=True, exist_ok=True)
        self.K.set_lease('serial-executor', 60, 'queue')
        self.assertIsNone(self.K.coordinator_live())
        self.assertIn('locked by lane serial-executor', self.K.lease_line())
        self.K.set_lease('interactive-night', 60, 'owner session')
        self.assertEqual(self.K.coordinator_live(), 'lease interactive-night')
        self.assertEqual(self.K.lease_line(), '')
        (self.K.k / 'LEASE').write_text('not json')
        self.assertIsNone(self.K.coordinator_live())

    def test_schedule_fires_once_per_applicable_day(self):
        today = dt.datetime.now()
        self.K.cfg['schedule'] = [{'at': '00:00', 'kind': 'CUTOFF', 'note': 'freeze scope'},
                                  {'at': '00:00', 'days': [(today + dt.timedelta(days=1)).strftime('%a')], 'kind': 'RELEASE-DAY'},
                                  {'at': '00:00', 'date': '2000-01-01', 'kind': 'DEADLINE'},
                                  {'at': '23:59' if today.strftime('%H:%M') < '23:59' else '00:00', 'kind': 'LATER'},
                                  {'kind': 'BROKEN'}]
        self.K.schedule_events()
        self.K.schedule_events()
        kinds = [e['kind'] for e in self.K.st['events'].values()]
        self.assertEqual(kinds.count('CUTOFF'), 1)
        self.assertNotIn('RELEASE-DAY', kinds)
        self.assertNotIn('DEADLINE', kinds)
        if today.strftime('%H:%M') < '23:59':
            self.assertNotIn('LATER', kinds)
        self.K.st['events'].clear()
        self.K.schedule_events()
        self.assertEqual(self.K.st['events'], {})   # acknowledged today's cutoff: it does not fire again today

    def test_handover_check_refuses_long_or_run_together_text(self):
        self.K.state_dir.mkdir(parents=True, exist_ok=True)
        good = self.K.state_dir / 'a-HANDOVER-20261101-0100.md'
        good.write_text('Release 15 is live. The songbook lane waits on /Users/stian/src/skard-state/x/READY-2.md.\n' * 10)
        self.assertEqual(self.K.handover_problems(good), [])
        bad = self.K.state_dir / 'b-HANDOVER-20261101-0200.md'
        bad.write_text('Owner Codexchat01a19402,appointed byStian. First release15code/subjectbatch integrated14e11b726,'
                       'feedbackregeneratedeff9c230e;mainclean. Itsthinworktreeautomaticallyremoved,preservedhandoff.')
        self.assertTrue(any('per word' in p or 'run-together' in p for p in self.K.handover_problems(bad)))
        long = self.K.state_dir / 'c-HANDOVER-20261101-0300.md'
        long.write_text('word ' * 700)
        self.assertTrue(any('characters (limit' in p for p in self.K.handover_problems(long)))
        self.assertEqual(self.K.handover(), long)

    def test_retire_cli_refuses_bad_handover_unless_forced(self):
        self.K.state_dir.mkdir(parents=True, exist_ok=True)
        (self.K.state_dir / 'x-HANDOVER-20261101-0300.md').write_text('a' * 3000)
        cfg = str(self.tmp / 'coordinator.json')
        run = lambda *a: subprocess.run([sys.executable, str(Path(__file__).with_name('lane-keeper.py')), 'retire',
                                         '--config', cfg, '--session', 'abc', *a], capture_output=True, text=True,
                                        env={**os.environ, 'HOME': str(self.tmp)})
        r = run()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn('retire refused', r.stdout)
        self.assertFalse((self.K.k / 'retired').exists())
        r = run('--force')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('abc', (self.K.k / 'retired').read_text())

    def append(self, sid, kind, t, **fields):
        with (self.tmp / f'{sid}.jsonl').open('a') as fh:
            fh.write(json.dumps({'type': kind, 'timestamp': self.iso(t), **fields}) + '\n')

    def test_metadata_mtime_never_extends_assistant_liveness(self):
        self.register('quiet', self.t - 4000, self.t - lk.COORD_LIVE - 1)
        for kind in ('attachment', 'ai-title', 'last-prompt', 'progress', 'system'):
            self.append('quiet', kind, self.t)
        self.assertIsNone(self.K.coordinator_live())

    def test_user_tool_result_counts_but_plain_user_prompt_does_not(self):
        self.register('working', self.t - 4000, self.t - lk.COORD_LIVE - 10)
        self.append('working', 'user', self.t, message={'content': 'hello'})
        self.assertIsNone(self.K.coordinator_live())
        self.append('working', 'user', self.t, message={'content': [
            {'type': 'tool_result', 'tool_use_id': 't1', 'content': 'done'}]})
        self.assertEqual(self.K.coordinator_live(), 'session working active')

    def test_invalid_tail_entries_do_not_hide_recent_assistant(self):
        self.register('working', self.t - 4000, self.t - 10)
        tr = self.tmp / 'working.jsonl'
        with tr.open('a') as fh:
            fh.write('not json\n')
            fh.write(json.dumps({'type': 'assistant', 'timestamp': 'invalid'}) + '\n')
            fh.write('{"type":"assistant",')  # in-flight append
        self.assertEqual(self.K.coordinator_live(), 'session working active')

    def test_dead_watch_pid_does_not_extend_a_quiet_coordinators_liveness(self):
        self.register('quiet', self.t - 4000, self.t - lk.COORD_LIVE - 1)
        child = subprocess.Popen(['true']); child.wait()
        (self.K.k / 'watch.heartbeat').write_text(f'quiet {child.pid}\n')
        self.assertIsNone(self.K.coordinator_live())

    def test_9bfba72f_monitor_stops_then_metadata_keeps_arriving(self):
        sid = '9bfba72f-13d0-493c-9525-e754bdfd80c4'
        self.register(sid, self.t - 9000, self.t - 80 * 60)  # finished 01:30
        touch(self.K.k / 'watch.heartbeat', self.t - 80 * 60)
        for minutes in (60, 40, 20, 0):
            self.append(sid, 'attachment', self.t - minutes * 60)
            self.append(sid, 'ai-title', self.t - minutes * 60)
            self.append(sid, 'last-prompt', self.t - minutes * 60)
        self.K.dry = True
        self.K.st['events'] = {'ready': {'lane': '/reader-readings', 'kind': 'READY',
                                       'detail': 'READY-1.md', 't': self.t - 17 * 60}}
        self.assertIsNone(self.K.coordinator_live())
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'], 1)

    def test_transcript_tail_is_bounded_and_does_not_use_mtime_when_no_work_is_found(self):
        tr = self.tmp / 'large.jsonl'
        old = json.dumps({'type': 'assistant', 'timestamp': self.iso(self.t - 4000)}) + '\n'
        recent = json.dumps({'type': 'assistant', 'timestamp': self.iso(self.t)}) + '\n'
        tr.write_text(old + ('{"type":"attachment","data":"padding"}\n' * 100) + recent + '{partial')
        with mock.patch.object(lk, 'TRANSCRIPT_TAIL', 256):
            self.assertAlmostEqual(lk.transcript_activity(tr), self.t, places=4)
            tr.write_text(old + ('{"type":"attachment","data":"padding"}\n' * 100))
            self.assertEqual(lk.transcript_activity(tr), 0)

    def test_assistant_timestamp_with_z_counts_even_when_file_mtime_is_old(self):
        self.register('recent', self.t - 4000, self.t - 4000)
        tr = self.tmp / 'recent.jsonl'
        tr.write_text(json.dumps({'type': 'assistant', 'timestamp': self.iso(self.t).replace('+00:00', 'Z')}) + '\n')
        os.utime(tr, (self.t - 4000, self.t - 4000))
        self.assertEqual(self.K.coordinator_live(), 'session recent active')

    def test_retired_id_cannot_revive_by_registry_or_transcript_writes(self):
        for sid in ('f57f51d7', '1f992bfb'):
            with self.subTest(sid=sid):
                self.retire_at(self.t - lk.RETIRE_GRACE - 1, sid)
                self.register(sid, self.t, self.t)
                self.assertIsNone(self.K.coordinator_live())
                (lk.REG / f'{sid}.json').unlink()

    def test_older_retired_ids_stay_retired_after_successor_retires(self):
        self.retire_at(self.t - 200, 'old')
        self.retire_at(self.t - 100, 'successor')
        self.register('old', self.t, self.t)
        self.assertIsNone(self.K.coordinator_live())

    def test_retired_id_cannot_revive_via_headless_pid_or_watch(self):
        self.retire_at(self.t - 100, 'old')
        (self.K.k / 'coordinator.session').write_text('old\n')
        touch(self.K.k / 'coordinator.pid', self.t)
        (self.K.k / 'watch.heartbeat').write_text('old 123\n')
        with mock.patch.object(lk, 'alive', return_value=True):
            self.assertIsNone(self.K.coordinator_live())

    def test_start_command_streams_with_session_id(self):
        cmd = lk.Keeper.coordinator_cmd('p', 'sid-1')
        joined = ' '.join(cmd)
        self.assertIn('--output-format stream-json', joined)
        self.assertIn('--verbose', cmd)
        self.assertIn('--session-id sid-1', joined)

    def test_claude_coordinator_runs_on_configured_model(self):
        self.K.cfg['coordinator']={'engine':'claude','model':'opus'}
        self.K.st['events']={'k':{'lane':'/lane','kind':'READY','detail':'checkpoint'}}
        with mock.patch.object(self.K,'coordinator_live',return_value=None), mock.patch.object(lk.subprocess,'Popen') as popen:
            popen.return_value.pid=99999999
            self.K.maybe_start_coordinator()
        command=popen.call_args.args[0]
        self.assertIn('claude', command)
        self.assertEqual(command[command.index('--model')+1], 'opus')

    def test_claude_coordinator_ignores_a_codex_model_name(self):
        self.assertNotIn('--model', lk.Keeper.coordinator_cmd('p', 'sid-1', 'gpt-6.1-sol'))

    def test_codex_successor_uses_adapter_and_run_specific_retirement(self):
        self.K.cfg['coordinator']={'engine':'codex','model':'fixture-model','effort':'medium'}
        self.K.st['events']={'k':{'lane':'/lane','kind':'READY','detail':'checkpoint'}}
        with mock.patch.object(self.K,'coordinator_live',return_value=None), mock.patch.object(lk.subprocess,'Popen') as popen:
            popen.return_value.pid=99999999
            self.K.maybe_start_coordinator()
        command=popen.call_args.args[0]
        self.assertIn(str(lk.SCRIPTS/'codex-coordinator.py'),command)
        self.assertIn('--reservation',command)
        self.assertIn('fixture-model',command)
        self.assertEqual(popen.call_args.kwargs['stdin'],subprocess.DEVNULL)
        self.assertTrue(popen.call_args.kwargs['start_new_session'])
        prompt=(self.K.k/'coordinator-prompt.txt').read_text()
        self.assertIn('$(cat ',prompt)
        self.assertIn('.session)',prompt)
        self.assertTrue((self.K.k/'coordinator.session').read_text().startswith('pending-'))

    def test_codex_engine_keeps_start_gap_daily_and_stuck_limits(self):
        self.K.dry=True
        self.K.cfg['coordinator']={'engine':'codex','max_starts_per_hour':1,'min_gap_minutes':10}
        self.K.st['events']={'k':{'lane':'/lane','kind':'READY','detail':'checkpoint'}}
        self.K.st['coordinator']={'day':time.strftime('%F'),'starts':1,'last':self.t-60}
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'],1)
        self.K.st['coordinator']['last']=self.t-1000
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'],2)
        self.K.st['coordinator']['last']=self.t-1000
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'],2)
        self.K.st['coordinator'].update(starts=0,same=2,last_keys=['k'],last=self.t-1000)
        self.K.maybe_start_coordinator()
        self.assertEqual(self.K.st['coordinator']['starts'],0)
        self.assertTrue((self.K.k/'COORDINATOR-STUCK.md').exists())


class RegistrationTest(unittest.TestCase):
    register = RetireTest.register
    iso = staticmethod(RetireTest.iso)

    def setUp(self):
        RetireTest.setUp(self)
        self.cfg = {**self.K.cfg}
        (self.K.repo / '.coordinator.json').write_text(json.dumps(self.cfg))
        self.sid = '1f10ba84-4b9b-418b-8680-8056e4917781'
        self.payload = {'session_id': self.sid, 'cwd': str(self.K.repo),
                        'transcript_path': str(self.tmp / 'watchdog.jsonl')}
        patcher = mock.patch.object(hook, 'REG', lk.REG)
        patcher.start(); self.addCleanup(patcher.stop)

    def call_hook(self, command, **updates):
        payload = {**self.payload, **updates, 'tool_input': {'command': command}}
        with mock.patch.object(hook.sys, 'argv', ['coordinator-hook.py', 'register']), \
             mock.patch.object(hook.sys, 'stdin', io.StringIO(json.dumps(payload))), \
             mock.patch.dict(os.environ, {'CLAUDE_CODE_SESSION_ID': self.sid}):
            hook.main()

    def test_non_coordinator_commands_and_quoted_watch_do_not_register(self):
        for command in ('lane-keeper.py tick', 'lane-keeper.py retire --session other',
                        'lane-keeper.py status', 'lane-keeper.py ack /lane handled',
                        'bash launch.sh campaign lane', 'bash drive-loop.sh /lane job 10 -- true',
                        "cat > HANDOVER.md <<'EOF'\nRun lane-keeper.py watch next.\nEOF"):
            with self.subTest(command=command):
                self.call_hook(command)
                self.assertFalse((lk.REG / f'{self.sid}.json').exists())

    def test_keeper_cli_never_registers_the_callers_environment_session(self):
        for args in (['status'], ['tick'], ['retire', '--session', 'other']):
            with self.subTest(args=args), \
                 mock.patch.object(lk.sys, 'argv', ['lane-keeper.py', *args, '--config', str(self.K.cfg_path)]), \
                 mock.patch.dict(os.environ, {'CLAUDE_CODE_SESSION_ID': self.sid}):
                lk.main()
                self.assertFalse((lk.REG / f'{self.sid}.json').exists())

    def test_actual_watch_session_can_register(self):
        (self.K.k / 'watch.heartbeat').write_text(f'{self.sid} {os.getpid()}\n')
        self.call_hook('python3 lane-keeper.py watch')
        self.assertEqual(json.loads((lk.REG / f'{self.sid}.json').read_text())['transcript'],
                         self.payload['transcript_path'])

    def test_only_started_headless_id_registers_not_callers_env_id(self):
        (self.K.k / 'coordinator.session').write_text('headless\n')
        (self.K.k / 'coordinator.pid').write_text(str(os.getpid()))
        self.call_hook('lane-keeper.py tick')
        self.assertFalse((lk.REG / f'{self.sid}.json').exists())
        self.call_hook('git status', session_id='headless')
        self.assertTrue((lk.REG / 'headless.json').exists())

    def test_retired_hook_cannot_reregister_and_removes_a_late_write(self):
        (self.K.k / 'watch.heartbeat').write_text(f'{self.sid} {os.getpid()}\n')
        self.K.retire(self.sid)
        self.call_hook('lane-keeper.py watch')
        self.assertFalse((lk.REG / f'{self.sid}.json').exists())
        self.register(self.sid, self.t, self.t)
        self.call_hook('git status')
        self.assertFalse((lk.REG / f'{self.sid}.json').exists())

    def test_watch_records_owner_and_removes_heartbeat_when_it_exits(self):
        def stop_watch(_):
            self.assertEqual((self.K.k / 'watch.heartbeat').read_text().split()[0], self.sid)
            self.call_hook('git status')
            self.assertTrue((lk.REG / f'{self.sid}.json').exists())
            raise KeyboardInterrupt
        with mock.patch.object(lk.sys, 'argv', ['lane-keeper.py', 'watch', '--config', str(self.K.cfg_path)]), \
             mock.patch.dict(os.environ, {'CLAUDE_CODE_SESSION_ID': self.sid}), \
             mock.patch.object(lk.time, 'sleep', side_effect=stop_watch):
            with self.assertRaises(KeyboardInterrupt):
                lk.main()
        self.assertFalse((self.K.k / 'watch.heartbeat').exists())


class FrictionTest(unittest.TestCase):
    setUp = RetireTest.setUp

    def lane(self):
        C=self.tmp/'campaign'; C.mkdir(exist_ok=True)
        d=C/'lane'; d.mkdir(exist_ok=True)
        (C/'costguard.py').write_text('fixture')
        (d/'pid').write_text('99999999')
        return C,d

    def test_keeper_launch_uses_versioned_guarded_launcher_for_old_campaign_copies(self):
        C,d=self.lane()
        (C/'launch.sh').write_text('unguarded old campaign launcher')
        with mock.patch.object(self.K,'run') as run:
            self.K.launch(C,d,'fixture')
        command=run.call_args.args[0]
        self.assertIn(str(lk.SCRIPTS/'launch.sh'),command)
        self.assertIn(f'CAMPAIGN_DIR={C}',command)

    def test_append_only_log_uses_latest_session_start_for_short_session_detection(self):
        C,d=self.lane()
        (d/'codex.log').write_text('session id: old\nnew session exited\n')
        (d/'fresh-at').write_text(str(self.t-15))
        (d/'session-at').write_text(str(self.t-10))
        with mock.patch.object(lk,'birth',return_value=self.t-5000), mock.patch.object(self.K,'run') as run:
            self.K.launch(C,d,'fixture')
        run.assert_not_called()
        self.assertIn('SHORT-SESSION',[e['kind'] for e in self.K.st['events'].values()])

    def test_append_only_log_does_not_revive_a_previous_sessions_archived_handoff(self):
        C,d=self.lane()
        (d/'codex.log').write_text('session id: old\nsession id: new\n')
        (d/'session-at').write_text(str(self.t-10))
        archived=d/'HANDOFF.0.md'; archived.write_text('previous queue')
        os.utime(archived,(self.t-100,self.t-100))
        with mock.patch.object(lk,'birth',return_value=self.t-5000):
            self.assertFalse(self.K.handoff(d))
        self.assertFalse((d/'HANDOFF.md').exists())

    def test_ready_scope_uses_head_and_does_not_treat_base_or_measurements_as_heads(self):
        repo=self.K.repo
        subprocess.run(['git','init','-q','-b','main',str(repo)],check=True)
        for key,val in [('user.email','t@example.invalid'),('user.name','Test')]:
            subprocess.run(['git','-C',str(repo),'config',key,val],check=True)
        subprocess.run(['git','-C',str(repo),'commit','--allow-empty','-qm','integrated'],check=True)
        sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        ready=self.tmp/'lane/READY-1.md';ready.parent.mkdir()
        ready.write_text(f'HEAD `{sha}`, base `abcdef123456`.\nMeasurement: 1234567 records.\n')
        scope=self.tmp/'RELEASE-SCOPE';scope.write_text('lane/READY-1\n')
        self.K.cfg['release_scope']=str(scope)
        self.K.check_release_scope()
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['RELEASE-READY'])

    def test_cost_cap_starts_approved_next_driver_without_a_resume(self):
        C,d=self.lane()
        (d/'NEXT-COMMAND').write_text(f'bash {lk.SCRIPTS / "drive-loop.sh"} --once {d} job 30 -- true\n')
        started=mock.Mock(pid=12345)
        def run(argv, **kwargs):
            return subprocess.CompletedProcess(argv,0,stdout='lane\n' if 'costguard.py' in str(argv) else '')
        with mock.patch.object(lk.subprocess,'run',side_effect=run), \
             mock.patch.object(lk.os,'kill'), mock.patch.object(lk.time,'sleep'), \
             mock.patch.object(self.K,'run',return_value=started) as spawn:
            self.K.costguard(C,['lane'])
        self.assertEqual(spawn.call_count,1)
        argv=spawn.call_args.args[0]
        self.assertIn('drive-loop.sh',' '.join(argv)); self.assertNotIn('resume.sh',' '.join(argv))
        self.assertEqual((d/'driver.pid').read_text().strip(),'12345')
        self.assertFalse((d/'NEXT-COMMAND').exists())

    def test_cost_cap_without_next_keeps_handoff_resume(self):
        C,d=self.lane()
        self.K.session_id=mock.Mock(return_value='11111111-1111-1111-1111-111111111111')
        with mock.patch.object(lk.subprocess,'run',side_effect=lambda argv, **kwargs: subprocess.CompletedProcess(argv,0,stdout='lane' if 'costguard.py' in str(argv) else '')), \
             mock.patch.object(lk.os,'kill',side_effect=ProcessLookupError), mock.patch.object(lk.time,'sleep'), \
             mock.patch.object(self.K,'run') as spawn:
            self.K.costguard(C,['lane'])
        self.assertIn('resume.sh',' '.join(spawn.call_args.args[0]))

    def test_cost_cap_without_verified_session_refuses_handoff_resume(self):
        C,d=self.lane()
        (d/'codex.log').write_text('documentation says `session id: <uuid>`\n')
        with mock.patch.object(lk.subprocess,'run',side_effect=lambda argv, **kwargs: subprocess.CompletedProcess(argv,0,stdout='lane' if 'costguard.py' in str(argv) else '')), \
             mock.patch.object(lk.os,'kill',side_effect=ProcessLookupError), mock.patch.object(lk.time,'sleep'), \
             mock.patch.object(self.K,'run') as spawn:
            self.K.costguard(C,['lane'])
        spawn.assert_not_called()
        self.assertIn('ENDED',[e['kind'] for e in self.K.st['events'].values()])

    @mock.patch.object(lk, "owns_process", return_value=True)
    def test_next_command_rejects_shell_and_other_lane_and_is_not_restarted_twice(self, owner):
        C,d=self.lane()
        for command in ('echo unsafe',f'bash {lk.SCRIPTS / "drive-loop.sh"} {C} job 30 -- true',
                        f'bash {lk.SCRIPTS / "drive-loop.sh"} {d} job 30 -- true\necho unsafe'):
            (d/'NEXT-COMMAND').write_text(command)
            with mock.patch.object(self.K,'run') as run:
                self.assertFalse(self.K.start_next_command(d)); run.assert_not_called()
        (d/'driver.pid').write_text(str(os.getpid()))
        (d/'NEXT-COMMAND').write_text(f'bash {lk.SCRIPTS / "drive-loop.sh"} {d} job 30 -- true')
        with mock.patch.object(self.K,'run') as run:
            self.assertTrue(self.K.start_next_command(d)); run.assert_not_called()

    def test_integrated_scope_emits_once_per_hash_and_waits_for_cycle(self):
        repo=self.K.repo
        subprocess.run(['git','init','-q','-b','main',str(repo)],check=True)
        for key,val in [('user.email','t@example.invalid'),('user.name','Test')]:
            subprocess.run(['git','-C',str(repo),'config',key,val],check=True)
        p=repo/'file';p.write_text('first')
        subprocess.run(['git','-C',str(repo),'add','file'],check=True)
        subprocess.run(['git','-C',str(repo),'commit','-qm','first'],check=True)
        sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        scope=self.tmp/'RELEASE-SCOPE';scope.write_text(sha+'\n')
        self.K.cfg['release_scope']=str(scope)
        hold=self.K.state_dir/'RELEASE-CYCLE-RUNNING';hold.write_text(f'pid={os.getpid()}\n')
        self.K.check_release_scope();self.assertFalse(self.K.st['events'])
        hold.unlink();self.K.check_release_scope()
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['RELEASE-READY'])
        self.K.st['events'].clear();self.K.check_release_scope();self.assertFalse(self.K.st['events'])
        scope.write_text(sha+'\n# revised scope\n');self.K.check_release_scope()
        self.assertEqual(len(self.K.st['events']),1)

    def test_next_command_really_runs_detached_in_a_temp_lane(self):
        C,d=self.lane()
        fake=self.tmp/'sleepsafe.py'
        fake.write_text('#!/usr/bin/env python3\nimport subprocess,sys\nsys.exit(subprocess.run(sys.argv[sys.argv.index("--")+1:]).returncode)\n')
        fake.chmod(0o755)
        output=self.tmp/'ran'
        import shlex
        command=['bash',str(lk.SCRIPTS/'drive-loop.sh'),'--once',str(d),'fixture','10','--',
                 sys.executable,'-c',f'from pathlib import Path; Path({str(output)!r}).write_text("yes")']
        (d/'NEXT-COMMAND').write_text(shlex.join(command)+'\n')
        processes=[]
        original=self.K.run
        def run(*args):
            process=original(*args);processes.append(process);return process
        with mock.patch.dict(os.environ,{'SLEEPSAFE':str(fake)}), mock.patch.object(self.K,'run',side_effect=run):
            self.assertTrue(self.K.start_next_command(d))
        try:
            self.assertEqual(processes[0].wait(timeout=15),0,(d/'driver.log').read_text())
        finally:
            if processes[0].poll() is None:
                os.killpg(processes[0].pid,15)
                processes[0].wait(timeout=5)
        self.assertEqual(output.read_text(),'yes')
        self.assertFalse((d/'NEXT-COMMAND').exists())

    @mock.patch.object(lk, "owns_process", return_value=True)
    def test_failed_job_beside_a_live_watcher_is_reported_once(self, owner):
        C,d=self.lane()
        (d/'pid').unlink()
        watch=d/'job-watch'; watch.mkdir(); (watch/'driver.pid').write_text(str(os.getpid()))
        job=d/'job-pilot'; job.mkdir(); (job/'driver.pid').write_text('99999999')
        (job/'DRIVER-FAILED.md').write_text('# Driver failure\nKeyError')
        self.K.tend(C,d)
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['DRIVER-FAILED'])
        (d/'HANDLED').write_text('checked')
        touch(d/'HANDLED',time.time()+5)
        self.K.clear_events({})
        self.K.tend(C,d)
        self.assertFalse(self.K.st['events'])

    @mock.patch.object(lk, "owns_process", return_value=True)
    def test_waiting_for_a_silent_heavy_slot_is_reported_from_process_tree(self, owner):
        C,d=self.lane();(d/'driver.pid').write_text(str(os.getpid()))
        tree=f'{os.getpid()} 1 bash drive-loop.sh\n123456 {os.getpid()} bash scripts/heavy.sh python3 tests/run_parallel.py\n123457 123456 sleep 30\n'
        with mock.patch.object(lk.subprocess,'run',return_value=subprocess.CompletedProcess([],0,stdout=tree)), \
             mock.patch.object(lk,'newest_in',return_value=self.t-lk.QUIET-1):
            self.K.tend(C,d)
        self.assertIn('HEAVY-WAIT',[e['kind'] for e in self.K.st['events'].values()])
        self.assertFalse((d/'STOP').exists())

    def test_scope_missing_commit_never_ready(self):
        scope=self.tmp/'RELEASE-SCOPE';scope.write_text('f'*40+'\n')
        self.K.cfg['release_scope']=str(scope)
        self.K.check_release_scope();self.assertFalse(self.K.st['events'])

    @mock.patch.object(lk, "owns_process", return_value=True)
    def test_waiting_on_heavy_lock_is_reported_without_stop_or_quiet(self, owner):
        C,d=self.lane()
        (d/'driver.pid').write_text(str(os.getpid()))
        (d/'driver.log').write_text('heavy.sh: memory free 9%, waiting\n')
        with mock.patch.object(lk,'newest_in',return_value=self.t-lk.QUIET-1):
            self.K.tend(C,d)
        self.assertIn('HEAVY-WAIT',[e['kind'] for e in self.K.st['events'].values()])
        self.assertNotIn('QUIET',[e['kind'] for e in self.K.st['events'].values()])
        self.assertFalse((d/'STOP').exists())


    @mock.patch.object(lk, "owns_process", return_value=True)
    def test_acknowledged_heavy_wait_stays_quiet_but_new_driver_reports(self, owner):
        C,d=self.lane()
        (d/'driver.pid').write_text(str(os.getpid()))
        touch(d/'driver.pid',self.t)
        (d/'driver.log').write_text('heavy.sh: memory free 9%, waiting\n')
        self.K.tend(C,d)
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['HEAVY-WAIT'])
        (d/'HANDLED').write_text('verified healthy wait')
        touch(d/'HANDLED',self.t+1)
        self.K.clear_events({})
        # Simulate several ticks, including a keeper reload after persisted ack.
        for _ in range(3):
            self.K.tend(C,d)
            self.assertFalse(self.K.st['events'])
        self.K.save()
        self.K=lk.Keeper(self.K.cfg_path)
        self.K.tend(C,d)
        self.assertFalse(self.K.st['events'])
        touch(d/'driver.pid',self.t+2)
        self.K.tend(C,d)
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['HEAVY-WAIT'])

    def test_acknowledged_heavy_wait_does_not_hide_ready_or_terminal(self):
        C,d=self.lane()
        (d/'driver.pid').write_text(str(os.getpid()))
        touch(d/'driver.pid',self.t)
        (d/'driver.log').write_text('heavy.sh: waiting for slots\n')
        (d/'HANDLED').write_text('verified healthy wait')
        touch(d/'HANDLED',self.t+1)
        (d/'READY-1.md').write_text('partial checkpoint')
        touch(d/'READY-1.md',self.t+2)
        self.K.tend(C,d)
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['READY'])
        (d/'driver.pid').write_text('99999999')
        (d/'DONE.md').write_text('queue outcomes')
        touch(d/'DONE.md',self.t+3)
        self.K.tend(C,d)
        self.assertIn('DONE',[e['kind'] for e in self.K.st['events'].values()])


    def test_review_on_ended_lane_raises_review_event(self):
        C,d=self.lane()
        (d/'STOP').write_text('stopped')
        (d/'DONE.md').write_text('fix ready; needs independent review')
        touch(d/'DONE.md',self.t)
        (d/'HANDLED').write_text('done acknowledged')
        touch(d/'HANDLED',self.t+1)
        self.K.tend(C,d)
        self.assertFalse(self.K.st['events'])
        (d/'REVIEW.md').write_text('## Verdict\nAPPROVE after 1 must-fix')
        touch(d/'REVIEW.md',self.t+2)
        self.K.tend(C,d)
        self.assertEqual([e['kind'] for e in self.K.st['events'].values()],['REVIEW'])
        self.K.clear_events({})
        (d/'HANDLED').write_text('must-fix applied')
        touch(d/'HANDLED',self.t+3)
        self.K.tend(C,d)
        self.assertFalse(self.K.st['events'])

    def test_old_or_live_lane_review_raises_nothing(self):
        C,d=self.lane()
        (d/'REVIEW.md').write_text('## Verdict\nAPPROVE')
        touch(d/'REVIEW.md',self.t-2*86400)
        self.K.tend(C,d)
        self.assertNotIn('REVIEW',[e['kind'] for e in self.K.st['events'].values()])
        (d/'pid').write_text(str(os.getpid()))
        touch(d/'pid',self.t); touch(d/'REVIEW.md',self.t+1)
        self.K.tend(C,d)
        self.assertNotIn('REVIEW',[e['kind'] for e in self.K.st['events'].values()])

    def test_review_on_stale_stopped_lane_still_raises_review_event(self):
        C,d=self.lane()
        (d/'STOP').write_text('stopped yesterday')
        touch(d/'STOP',self.t-2*86400)
        (d/'REVIEW.md').write_text('## Verdict\nAPPROVE after 1 must-fix')
        touch(d/'REVIEW.md',self.t)
        self.K.tend(C,d)
        self.assertIn('REVIEW',[e['kind'] for e in self.K.st['events'].values()])

    def test_review_left_to_restarted_worker_when_keeper_continues_lane(self):
        C,d=self.lane()
        (d/'HANDOFF.md').write_text('continue the queue')
        touch(d/'HANDOFF.md',self.t-60)
        (d/'REVIEW.md').write_text('## Verdict\nAPPROVE after 1 must-fix')
        touch(d/'REVIEW.md',self.t)
        with mock.patch.object(self.K,'launch',return_value=True) as launch:
            self.K.tend(C,d)
        launch.assert_called_once()
        self.assertNotIn('REVIEW',[e['kind'] for e in self.K.st['events'].values()])

class SessionGuardTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.C=self.root/'campaign';self.d=self.C/'lane';self.d.mkdir(parents=True)
        (self.C/'briefs').mkdir();(self.C/'briefs/lane.md').write_text('fixture')
        (self.d/'codex.log').write_text('session id: 11111111-1111-1111-1111-111111111111\n')
        self.codex_home=self.root/'codex-home'
        session=self.codex_home/'sessions/2026/10/31/rollout-11111111-1111-1111-1111-111111111111.jsonl'
        session.parent.mkdir(parents=True)
        session.write_text(json.dumps({'type':'session_meta','payload':{'id':'11111111-1111-1111-1111-111111111111'}})+'\n')
        self.msg=self.root/'message';self.msg.write_text('continue')
        self.bin=self.root/'bin';self.bin.mkdir()
        codex=self.bin/'codex';codex.write_text('#!/bin/sh\necho "session id: 22222222-2222-2222-2222-222222222222"\n');codex.chmod(0o755)
        self.env={**os.environ,'PATH':str(self.bin)+':'+os.environ['PATH'],'REPO':str(self.root),
                  'CAMPAIGN_DIR':str(self.C),'ALLOW_UNWATCHED':'1','AGENTS_BUDGET':str(self.C/'no-budget.json'),'AGENTS_BUDGET_DIR':str(self.C/'no-holds'),'CODEX_HOME':str(self.codex_home)}

    def call(self,script):
        args=[str(self.C),'lane',str(self.msg)] if script=='resume.sh' else ['lane']
        return subprocess.run(['bash',str(lk.SCRIPTS/script),*args],env=self.env,capture_output=True,text=True,timeout=5)

    def test_both_entrypoints_refuse_live_or_recent_launch_without_touching_log(self):
        for script in ('launch.sh','resume.sh'):
            for live in (True,False):
                with self.subTest(script=script,live=live):
                    (self.d/'pid').write_text(str(os.getpid()) if live else '99999999')
                    if not live:(self.d/'session-at').write_text(str(int(time.time())))
                    before=(self.d/'codex.log').read_bytes()
                    self.assertNotEqual(self.call(script).returncode,0)
                    self.assertEqual((self.d/'codex.log').read_bytes(),before)

    def test_concurrent_resume_has_one_winner_and_preserves_session_id(self):
        argv=['bash',str(lk.SCRIPTS/'resume.sh'),str(self.C),'lane',str(self.msg)]
        procs=[subprocess.Popen(argv,env=self.env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(2)]
        results=[p.communicate(timeout=5) for p in procs]
        self.assertEqual(sorted(p.returncode for p in procs),[0,3],results)
        self.assertIn('session id: 11111111-1111-1111-1111-111111111111',(self.d/'codex.log').read_text())

    def test_concurrent_launch_and_resume_have_one_winner(self):
        commands=[['bash',str(lk.SCRIPTS/'launch.sh'),'lane'],
                  ['bash',str(lk.SCRIPTS/'resume.sh'),str(self.C),'lane',str(self.msg)]]
        procs=[subprocess.Popen(argv,env=self.env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for argv in commands]
        results=[p.communicate(timeout=5) for p in procs]
        self.assertEqual(sorted(p.returncode for p in procs),[0,3],results)
        self.assertIn('session id: 11111111-1111-1111-1111-111111111111',(self.d/'codex.log').read_text())

    def test_echoed_placeholder_does_not_replace_actual_header(self):
        log=self.d/'codex.log'
        log.write_text(log.read_text()+'launch.sh writes `session id: <uuid>` in logs\nsession id: <uuid>\n')
        self.assertEqual(lk.last_session_id(log),'11111111-1111-1111-1111-111111111111')
        with mock.patch.object(lk,'CODEX_SESSIONS',self.codex_home/'sessions'):
            self.assertEqual(lk.Keeper.session_id(None,self.d),'11111111-1111-1111-1111-111111111111')

    def test_latest_unknown_uuid_never_falls_back_to_previous_session(self):
        log=self.d/'codex.log'
        log.write_text(log.read_text()+'session id: 99999999-9999-9999-9999-999999999999\n')
        self.assertEqual(lk.last_session_id(log),'99999999-9999-9999-9999-999999999999')
        with mock.patch.object(lk,'CODEX_SESSIONS',self.codex_home/'sessions'):
            self.assertIsNone(lk.Keeper.session_id(None,self.d))
        result=self.call('resume.sh')
        self.assertEqual(result.returncode,2,result.stdout+result.stderr)
        self.assertNotIn('resumed lane',result.stdout)
        self.assertFalse((self.d/'pid').exists())

    def test_placeholder_only_log_never_starts_a_session(self):
        (self.d/'codex.log').write_text('session id: <uuid>\n')
        result=self.call('resume.sh')
        self.assertEqual(result.returncode,2,result.stdout+result.stderr)
        self.assertFalse((self.d/'pid').exists())

    def test_mismatched_local_metadata_refuses_resume(self):
        session=next((self.codex_home/'sessions').glob('*/*/*/*.jsonl'))
        session.write_text(json.dumps({'type':'session_meta','payload':{'id':'other-session'}})+'\n')
        self.assertEqual(self.call('resume.sh').returncode,2)

    def test_append_only_headers_and_json_thread_started_choose_latest(self):
        log=self.d/'codex.log'
        # Exercise a header crossing a backwards-read block boundary.
        log.write_text('session id: 11111111-1111-1111-1111-111111111111\n'+'x'*65510+'\n'+'session id: 22222222-2222-2222-2222-222222222222\n'+'y'*65510)
        self.assertEqual(lk.last_session_id(log),'22222222-2222-2222-2222-222222222222')
        with log.open('a') as stream:
            stream.write('\n'+json.dumps({'type':'thread.started','thread_id':'33333333-3333-3333-3333-333333333333'})+'\n')
        self.assertEqual(lk.last_session_id(log),'33333333-3333-3333-3333-333333333333')


class ClaudeEngineTest(unittest.TestCase):
    """Lanes whose model file names a Claude model run `claude -p` instead of `codex exec`."""
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.C=self.root/'campaign';self.d=self.C/'lane';self.d.mkdir(parents=True)
        (self.C/'briefs').mkdir();(self.C/'briefs/lane.md').write_text('BRIEF-FIXTURE')
        self.msg=self.root/'message';self.msg.write_text('MESSAGE-FIXTURE')
        self.bin=self.root/'bin';self.bin.mkdir()
        self.calls=self.root/'calls'
        for name in ('claude','codex'):
            f=self.bin/name
            f.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                         f'open({str(self.calls)!r},"a").write(json.dumps({{"bin":{name!r},"argv":sys.argv[1:],'
                         '"key":os.environ.get("ANTHROPIC_API_KEY")})+"\\n")\n')
            f.chmod(0o755)
        self.home=self.root/'claude-home'
        self.env={**os.environ,'PATH':str(self.bin)+':'+os.environ['PATH'],'REPO':str(self.root),'CAMPAIGN_DIR':str(self.C),
                  'ALLOW_UNWATCHED':'1','AGENTS_BUDGET':str(self.root/'no-budget.json'),'AGENTS_BUDGET_DIR':str(self.root/'no-holds'),'ANTHROPIC_API_KEY':'sk-fixture','CLAUDE_CONFIG_DIR':str(self.home)}

    def run_script(self,script,*args):
        r=subprocess.run(['bash',str(lk.SCRIPTS/script),*args],env=self.env,capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        for _ in range(50):   # the worker is started with nohup in the background
            if self.calls.exists() and self.calls.read_text().strip(): break
            time.sleep(0.1)
        return [json.loads(l) for l in self.calls.read_text().splitlines()]

    def claude_session(self,sid):
        p=self.home/'projects'/'-fixture-repo'; p.mkdir(parents=True,exist_ok=True); (p/f'{sid}.jsonl').write_text('{}\n')

    def test_launch_with_claude_model_starts_claude_with_session_id_in_log(self):
        calls=self.run_script('launch.sh','lane','sonnet','high')
        self.assertEqual([c['bin'] for c in calls],['claude'])
        argv=calls[0]['argv']
        for flag in ('-p','--verbose'): self.assertIn(flag,argv)
        self.assertEqual(argv[argv.index('--model')+1],'sonnet')
        self.assertEqual(argv[argv.index('--permission-mode')+1],'bypassPermissions')
        self.assertEqual(argv[argv.index('--output-format')+1],'stream-json')
        sid=argv[argv.index('--session-id')+1]
        self.assertIn('BRIEF-FIXTURE',argv[argv.index('-p')+1])
        self.assertIsNone(calls[0]['key'])
        self.assertEqual(lk.last_session_id(self.d/'codex.log'),sid)
        self.assertEqual((self.d/'model').read_text().split()[0],'sonnet')
        self.assertTrue((self.d/'pid').exists() and (self.d/'session-at').exists())

    def test_launch_with_codex_model_keeps_codex(self):
        calls=self.run_script('launch.sh','lane','gpt-6.1-sol','medium')
        self.assertEqual([c['bin'] for c in calls],['codex'])
        self.assertEqual(calls[0]['argv'][:3],['exec','-m','gpt-6.1-sol'])

    def test_resume_claude_lane_resumes_its_claude_session(self):
        (self.d/'codex.log').write_text('session id: 11111111-2222-3333-4444-555555555555\n')
        (self.d/'model').write_text('opus high\n')
        self.claude_session('11111111-2222-3333-4444-555555555555')
        calls=self.run_script('resume.sh',str(self.C),'lane',str(self.msg))
        self.assertEqual([c['bin'] for c in calls],['claude'])
        argv=calls[0]['argv']
        self.assertEqual(argv[argv.index('--resume')+1],'11111111-2222-3333-4444-555555555555')
        self.assertIn('MESSAGE-FIXTURE',argv); self.assertIn('-p',argv); self.assertNotIn('--session-id',argv)
        self.assertEqual(argv[argv.index('--permission-mode')+1],'bypassPermissions')
        self.assertIsNone(calls[0]['key'])

    def test_switch_from_codex_to_claude_starts_fresh_claude_session_with_handoff(self):
        (self.d/'codex.log').write_text('session id: 33333333-3333-3333-3333-333333333333\n')
        (self.d/'model').write_text('sonnet medium\n')   # rewritten by the coordinator from a Codex model
        (self.d/'HANDOFF.md').write_text('HANDOFF-FIXTURE')
        calls=self.run_script('resume.sh',str(self.C),'lane',str(self.msg))
        self.assertEqual([c['bin'] for c in calls],['claude'])
        argv=calls[0]['argv']
        self.assertNotIn('--resume',argv)
        sid=argv[argv.index('--session-id')+1]
        prompt=argv[argv.index('-p')+1]
        self.assertIn('BRIEF-FIXTURE',prompt); self.assertIn('HANDOFF-FIXTURE',prompt)
        self.assertEqual(argv[argv.index('--model')+1],'sonnet')
        self.assertEqual(lk.last_session_id(self.d/'codex.log'),sid)

    def test_keeper_session_id_accepts_claude_session_file_for_claude_lane(self):
        (self.d/'codex.log').write_text('session id: 44444444-4444-4444-4444-444444444444\n'); (self.d/'model').write_text('sonnet medium\n')
        with mock.patch.object(lk,'CLAUDE_PROJECTS',self.home/'projects'):
            self.assertIsNone(lk.Keeper.session_id(None,self.d))
            self.claude_session('44444444-4444-4444-4444-444444444444')
            self.assertEqual(lk.Keeper.session_id(None,self.d),'44444444-4444-4444-4444-444444444444')

    def test_keeper_resume_of_switched_lane_launches_fresh(self):
        K=mock.Mock(); K.dry=False
        (self.d/'codex.log').write_text('session id: 33333333-3333-3333-3333-333333333333\n'); (self.d/'model').write_text('opus high\n')
        with mock.patch.object(lk,'CLAUDE_PROJECTS',self.home/'projects'):
            K.session_id=lambda d: lk.Keeper.session_id(K,d)
            lk.Keeper.resume(K,self.C,self.d,self.msg,'continue #1')
        K.launch.assert_called_once()
        K.run.assert_not_called(); K.event.assert_not_called()

    def test_codex_lane_without_session_still_ends(self):
        K=mock.Mock()
        (self.d/'codex.log').write_text('session id: gone\n'); (self.d/'model').write_text('gpt-6.1-sol medium\n')
        K.session_id=lambda d: lk.Keeper.session_id(K,d)
        lk.Keeper.resume(K,self.C,self.d,self.msg,'continue #1')
        K.launch.assert_not_called(); K.event.assert_called_once()

    def test_claude_limit_messages_count_as_capacity(self):
        for line in ('{"type":"result","is_error":true,"result":"Claude AI usage limit reached|1793432400"}',
                     '{"type":"result","is_error":true,"result":"API Error: 529 {\\"type\\":\\"error\\",\\"error\\":{\\"type\\":\\"overloaded_error\\"}}"}',
                     '{"type":"result","is_error":true,"result":"API Error: 429 rate_limit_error"}',
                     '{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":1793432400}}',
                     "You've hit your session limit \u00b7 resets 4am"):
            with self.subTest(line=line): self.assertTrue(lk.TRANSIENT.search(line))
        self.assertFalse(lk.TRANSIENT.search('{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1}}'))

    def test_costguard_skips_claude_lanes_and_reads_stream_json_without_crashing(self):
        (self.d/'model').write_text('sonnet medium\n')
        (self.d/'codex.log').write_text('session id: abc\n{"type":"system","subtype":"init"}\n{"type":"result","usage":{"input_tokens":5}}\n')
        r=subprocess.run([sys.executable,str(lk.SCRIPTS/'costguard.py'),'lane'],env={**self.env,'CAMPAIGN_DIR':str(self.C)},
                         capture_output=True,text=True,timeout=10)
        self.assertEqual((r.returncode,r.stdout.strip()),(0,''),r.stderr)
        self.assertIn('claude',(self.C/'COST.md').read_text())


class RunawayFixture:
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.repo = self.tmp / 'repo'; self.wt = self.repo / '.claude/worktrees/lane-a'; self.wt.mkdir(parents=True)
        self.C = self.tmp / 'campaign'; self.d = self.C / 'lane'; self.d.mkdir(parents=True)
        self.cfg_extra = {}
        self.disk, self.swap = 100.0, 1.0
        self.killed = []
        self.table = {}
        self.cwd = {}

    def keeper(self, **extra):
        cfg = self.tmp / 'coordinator.json'
        cfg.write_text(json.dumps({'repo': str(self.repo), 'campaigns': [str(self.C)], 'state': str(self.tmp / 'state'),
                                   'disk_watch': [str(self.repo)], **extra}))
        return lk.Keeper(cfg)

    def proc(self, pid, cmd, ppid=1, age=3600, rss=6_000_000, pgid=None):
        self.table[pid] = {'pid': pid, 'ppid': ppid, 'pgid': pgid or pid, 'age': age, 'rss': rss, 'cmd': cmd}

    def scan(self, K):
        with mock.patch.object(lk, 'ps_table', return_value=self.table), \
             mock.patch.object(lk, 'proc_cwds', side_effect=lambda pids: {p: self.cwd[p] for p in pids if p in self.cwd}), \
             mock.patch('driver_state.process_cwd', side_effect=lambda pid: self.cwd.get(int(pid), '')),  \
             mock.patch.object(lk, 'disk_free_gb', side_effect=lambda p: self.disk), \
             mock.patch.object(lk, 'swap_used_gb', side_effect=lambda: self.swap), \
             mock.patch.object(lk, 'top_processes', return_value='1 7366M python3 run_unit.py'), \
             mock.patch.object(lk, 'largest_dirs', return_value='13.0G /repo/data'), \
             mock.patch.object(lk.Keeper, 'kill_pids', side_effect=lambda pids, why: self.killed.append(sorted(pids))):
            K.runaways()

    def kinds(self, K):
        return [e['kind'] for e in K.st['events'].values()]


class RunningLanesTest(RunawayFixture, unittest.TestCase):
    """21 Nov 2026: integrate, pool and factory job drivers filled target_lanes, so IDLE-CAPACITY never fired."""

    def test_only_briefed_lanes_count_toward_target(self):
        (self.C / 'briefs').mkdir()
        (self.C / 'briefs' / 'lane.md').write_text('# Lane lane\n')
        (self.d / 'pid').write_text(str(os.getpid()))
        for job in ('batch-integrate-20261121-1245', 'sprint-pool-cutoff-20261121', 'limits-bridge-20261118-1050'):
            (self.C / job).mkdir()
            (self.C / job / 'driver.pid').write_text(str(os.getpid()))
        K = self.keeper()
        with mock.patch.object(lk, 'alive', return_value=True):
            self.assertEqual([d.name for d in K.running_lanes()], ['lane'])

    def test_briefed_lane_with_driver_job_counts(self):
        (self.C / 'briefs').mkdir()
        (self.C / 'briefs' / 'lane.md').write_text('# Lane lane\n')
        (self.d / 'cycle-proof').mkdir()
        (self.d / 'cycle-proof' / 'driver.pid').write_text(str(os.getpid()))
        K = self.keeper()
        with mock.patch.object(lk, 'alive', side_effect=lambda f, pid=None: Path(f).name == 'driver.pid'):
            self.assertEqual([d.name for d in K.running_lanes()], ['lane'])


class RunawayTest(RunawayFixture, unittest.TestCase):
    """ORPHAN / STOPPED-BUT-RUNNING / STALE-PREVIEW / RESOURCE-FLOOR checks in the keeper tick."""
    def test_orphan_under_worktree_is_reported_not_reaped_by_default(self):
        self.proc(500, f'python3 tests/run_parallel.py'); self.cwd[500] = str(self.wt)
        self.proc(501, 'python3 tests/run_unit.py test_ui301', ppid=500, pgid=500)
        K = self.keeper(); self.scan(K)
        self.assertEqual(self.kinds(K), ['ORPHAN'])
        self.assertIn('500', next(iter(K.st['events'].values()))['detail'])
        self.assertEqual(self.killed, [])

    def test_orphan_reaped_with_its_tree_when_enabled(self):
        self.proc(500, f'python3 {self.wt}/tests/run_parallel.py')
        self.proc(501, 'python3 tests/run_unit.py', ppid=500, pgid=500)
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.killed, [[500, 501]])

    def test_detached_validation_spared_by_live_session_in_same_worktree(self):
        # Its argv already contains the worktree; cwd still needs looking up.
        self.proc(500, f'python3 {self.wt}/validate.py')
        self.proc(501, 'python child.py', ppid=500)
        self.proc(600, 'codex', ppid=7)
        self.cwd.update({500: str(self.wt / 'tests'), 600: str(self.wt)})
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertNotIn('ORPHAN', self.kinds(K))
        self.assertEqual(self.killed, [])
        self.table.pop(600)
        self.scan(K)
        self.assertEqual(self.killed, [[500, 501]])

    def test_recent_lane_write_protects_registry_named_worktree(self):
        (self.d / 'driver.pid').write_text('99999999')
        registry = self.tmp / 'registry'; registry.mkdir()
        (registry / (self.d.name + '.json')).write_text(json.dumps({'path': str(self.wt)}))
        self.proc(500, 'python validate.py'); self.cwd[500] = str(self.wt)
        K = self.keeper(reap_orphans=True)
        with mock.patch.dict(os.environ, {'LANE_REGISTRY_DIR': str(registry)}):
            self.scan(K)
        self.assertEqual(self.killed, [])

    def test_recent_lane_write_protects_only_its_worktree_for_thirty_minutes(self):
        tree = self.wt.parent / self.d.name; tree.mkdir()
        (self.d / 'driver.pid').write_text('99999999')
        log = self.d / 'validation.log'; log.write_text('validation still running')
        self.proc(500, 'python validate.py')
        self.proc(600, 'python stale.py')
        self.cwd.update({500: str(tree), 600: str(self.wt)})
        K = self.keeper(reap_orphans=True)
        at = time.time()
        for f in self.d.iterdir():
            os.utime(f, (at - 1799, at - 1799))
        with mock.patch.object(lk, 'now', return_value=at):
            self.scan(K)
        self.assertEqual(self.killed, [[600]])
        self.assertIn('ORPHAN', (K.k / 'EVENTS').read_text())
        with mock.patch.object(lk, 'now', return_value=at + 2):
            self.scan(K)
        self.assertIn([500], self.killed)

    def test_seal_runs_are_never_reaped(self):
        # 1 Nov 2026: a 5.3 GB seal-to-box of campaign evidence ran detached from the session that started it
        self.proc(700, f'python3 /Users/x/.agents/bin/sleepsafe.py --name seal-skard-lane-evidence -- seal-to-box ev {self.C}/lane/http')
        self.proc(701, f'rsync -a {self.C}/lane/http box:', ppid=700)
        self.proc(702, f'/Users/x/src/storage/tools/seal-to-box ev {self.C}/lane/images')
        self.proc(500, f'python3 {self.wt}/tests/run_parallel.py')
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.killed, [[500]])

    def test_release_and_heavy_holders_protect_wrapper_and_descendants(self):
        for heavy in (False, True):
            with self.subTest(heavy=heavy):
                self.killed.clear()
                self.proc(500, f'bash {self.wt}/release-wrapper.sh')
                self.proc(501, 'bash release_cycle.sh --full', ppid=500)
                self.proc(502, 'node export-structured.mjs', ppid=501)
                self.proc(600, f'python3 {self.wt}/unrelated.py')
                K = self.keeper(reap_orphans=True)
                K.state_dir.mkdir(parents=True, exist_ok=True)
                hold = K.state_dir / 'RELEASE-CYCLE-RUNNING'
                hold.unlink(missing_ok=True)
                if heavy:
                    lock = K.state_dir / '.heavy.exclusive'
                    lock.mkdir(exist_ok=True); (lock/'pid').write_text('501')
                else:
                    hold.write_text('pid=501\nstage=export\n')
                self.scan(K)
                self.assertEqual(self.killed, [[600]])

    def test_stopped_lane_cannot_override_active_release_protection(self):
        self.proc(700, f'bash drive-loop.sh {self.d} release 172800')
        self.proc(701, 'bash release_cycle.sh --full', ppid=700)
        (self.d/'driver.pid').write_text('700')
        stop=self.d/'STOP';stop.write_text('batch freeze');touch(stop,time.time()-700)
        K=self.keeper(reap_orphans=True)
        K.state_dir.mkdir(parents=True,exist_ok=True)
        (K.state_dir/'RELEASE-CYCLE-RUNNING').write_text('pid=701\nstage=gate\n')
        with mock.patch.object(lk,'alive',return_value=True): self.scan(K)
        self.assertEqual(self.killed, [])

    def test_not_orphans_young_outside_lanes_tracked_or_sessions(self):
        self.proc(600, f'python3 {self.wt}/x.py', age=60)                       # younger than 30 min
        self.proc(601, 'python3 /elsewhere/daemon.py')                          # not under a lane root
        self.proc(602, f'bash drive-loop.sh {self.C}/lane job 3000')            # the lane's tracked driver
        (self.d / 'driver.pid').write_text('602')
        self.proc(603, f'/Users/x/.local/bin/claude -p "work in {self.wt}"')    # a session
        self.proc(604, f'node {self.wt}/thing.js', ppid=603)                    # inside a session's tree, not ppid 1
        self.proc(605, f'python3 {self.wt}/coordinator-child.py')
        (self.tmp / 'state/keeper').mkdir(parents=True); (self.tmp / 'state/keeper/coordinator.pid').write_text('605')
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.kinds(K), []); self.assertEqual(self.killed, [])

    def test_owned_drive_loop_two_folders_deep_is_not_reaped(self):
        # 19 Nov 12:21: the ORPHAN pass killed <lane>/mac-reading/reading-job at 31 minutes
        (self.d / 'HANDOFF.md').write_text('reading')
        job = self.d / 'mac-reading' / 'reading-job'; job.mkdir(parents=True)
        (job / 'driver.cmd').write_text(json.dumps({'args': ['--once', str(job), 'reader', '30', '--', 'python3', 'r.py'], 'cwd': str(self.d)}))
        (job / 'driver.pid').write_text('800')
        self.proc(800, f'/bin/bash /x/drive-loop.sh --once {job} reader 30 -- python3 r.py'); self.cwd[800] = str(self.d)
        self.proc(801, 'python3 r.py', ppid=800, pgid=800)
        # Same command, but the marker names another pid: no protection by command text alone
        fake = self.d / 'other' / 'job'; fake.mkdir(parents=True)
        (fake / 'driver.cmd').write_text(json.dumps({'args': ['--once', str(fake), 'reader', '30', '--', 'python3', 'r.py'], 'cwd': str(self.d)}))
        (fake / 'driver.pid').write_text('1')
        self.proc(900, f'/bin/bash /x/drive-loop.sh --once {fake} reader 30 -- python3 r.py'); self.cwd[900] = str(self.d)
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.killed, [[900]])

    def test_waiter_named_in_any_pid_file_is_not_reaped(self):
        # 24 Nov 00:14 (and 21 Nov 19:08): a relaunched waiter written to driver2.pid was reaped as an ORPHAN
        (self.d / 'driver.pid').write_text('1')
        (self.d / 'driver2.pid').write_text('610')
        self.proc(610, 'bash run2.sh'); self.cwd[610] = str(self.d)
        self.proc(611, 'sleep 60', ppid=610)
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.killed, [])

    def test_pid_file_holding_one_does_not_protect_orphans(self):
        self.proc(1, '/sbin/launchd', ppid=0)  # a real ps table always has init
        (self.d / 'driver.pid').write_text('1')
        (self.d / 'job').mkdir(); (self.d / 'job' / 'waiter.pid').write_text('1\n')
        self.proc(620, f'python3 {self.wt}/stale.py'); self.cwd[620] = str(self.wt)
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.killed, [[620]])

    def test_keeper_never_reaps_its_own_tree(self):
        self.proc(os.getpid(), f'python3 {self.wt}/lane-keeper.py tick')
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.killed, [])

    def test_orphan_reported_once_even_after_ack(self):
        self.proc(500, f'python3 {self.wt}/run_parallel.py')
        K = self.keeper(); self.scan(K)
        (K.k / 'HANDLED').write_text('acked'); K.clear_events({})
        self.scan(K)
        self.assertEqual(self.kinds(K), [])

    def test_stopped_lane_driver_alive_after_ten_minutes(self):
        self.proc(700, f'bash drive-loop.sh {self.d} job 172800 -- true')
        (self.d / 'driver.cmd').write_text(json.dumps({'cwd':str(self.repo),'args':[str(self.d),'job','172800','--','true']}))
        self.cwd[700] = str(self.repo)
        self.proc(701, 'python3 sleepsafe.py --name job --limit 172800 -- python3 driver.py', ppid=700, pgid=700)
        (self.d / 'driver.pid').write_text('700')
        stop = self.d / 'STOP'; stop.write_text('stop'); touch(stop, time.time() - 300)
        with mock.patch.object(lk, 'alive', side_effect=lambda f, pid=None: f.name == 'driver.pid'):
            K = self.keeper(reap_orphans=True); self.scan(K)
            self.assertEqual((self.kinds(K), self.killed), ([], []))
            touch(stop, time.time() - 700); self.scan(K)
        self.assertEqual(self.kinds(K), ['STOPPED-BUT-RUNNING'])
        self.assertEqual(self.killed, [[700, 701]])

    def test_stale_preview_from_ended_session(self):
        self.proc(800, f'node {self.repo}/web/delivery/local.mjs --export x', age=7 * 3600)
        self.proc(801, f'node {self.wt}/web/delivery/local.mjs', age=7 * 3600, ppid=803)
        self.proc(803, '/Users/x/.local/bin/claude --dangerously-skip-permissions', ppid=5)   # live session
        self.proc(802, f'node {self.wt}/web/delivery/local.mjs', age=2 * 3600)
        K = self.keeper(reap_orphans=True); self.scan(K)
        self.assertEqual(self.kinds(K), ['STALE-PREVIEW'])
        self.assertEqual(self.killed, [[800]])

    def test_resource_floor_once_per_hour_with_top_and_dirs(self):
        K = self.keeper(); self.scan(K)
        self.assertEqual(self.kinds(K), [])
        self.disk, self.swap = 18.0, 45.0
        self.scan(K); self.scan(K)
        self.assertEqual(self.kinds(K), ['RESOURCE-FLOOR'])
        detail = next(iter(K.st['events'].values()))['detail']
        for part in ('18.0 GB', '45.0 GB', 'run_unit.py', '/repo/data'): self.assertIn(part, detail)

    def test_resource_floor_config(self):
        self.disk = 18.0
        K = self.keeper(disk_floor_gb=10, swap_ceiling_gb=50); self.scan(K)
        self.assertEqual(self.kinds(K), [])

    def test_real_orphan_is_killed(self):
        """A real double-forked sleep under a temp worktree: reparented to pid 1, then reaped."""
        marker = f'reaper-fixture-{os.getpid()}'
        subprocess.run(['sh', '-c', f'cd {self.wt} && (python3 -c "import time; time.sleep(300)" {marker} '
                        '</dev/null >/dev/null 2>&1 &)'], check=True, timeout=10)
        time.sleep(0.5)
        table = lk.ps_table()
        pids = [p for p, r in table.items() if marker in r['cmd'] and r['ppid'] == 1]
        if not pids: self.skipTest('orphans are not reparented to pid 1 here')
        K = self.keeper(reap_orphans=True, orphan_age_minutes=0, reap_grace_seconds=2)
        with mock.patch.object(lk, 'disk_free_gb', return_value=100.0), mock.patch.object(lk, 'swap_used_gb', return_value=0.0):
            K.runaways()
        time.sleep(0.3)
        self.assertFalse([p for p, r in lk.ps_table().items() if marker in r['cmd']])
        self.assertIn('ORPHAN', self.kinds(K))

    def test_etime_parsing(self):
        self.assertEqual([lk.etime_seconds(s) for s in ('05', '01:02', '03:00:01', '02-01:00:00')], [5, 62, 10801, 176400])


class DiskHookTest(unittest.TestCase):
    """A slow disk hook (du over a large state tree) must not hold the tick: events wait behind it."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        (self.tmp / 'repo').mkdir()
        cfg = self.tmp / 'coordinator.json'
        cfg.write_text(json.dumps({'repo': str(self.tmp / 'repo'), 'campaigns': [], 'state': str(self.tmp / 'state'),
                                   'disk_hooks': {'hourly': [['sleep', '5']]}}))
        self.K = lk.Keeper(cfg)

    def test_slow_hook_returns_at_once_and_is_not_started_twice(self):
        t0 = time.time()
        self.K.disk_hooks()
        self.assertLess(time.time() - t0, 2)
        pidfile = self.K.k / 'disk-hook-hourly.pid'
        self.assertTrue(lk.alive(pidfile))
        first = pidfile.read_text().split()[0]
        self.addCleanup(lambda: os.killpg(int(first), signal.SIGTERM))
        self.K.st['disk_hooks']['hourly'] = 0          # due again while the first is still running
        self.K.disk_hooks()
        self.assertEqual(pidfile.read_text().split()[0], first)
        self.assertEqual(self.K.st['disk_hooks']['hourly'], 0)


class ResourceFloorAckTest(RunawayFixture, unittest.TestCase):
    """An acknowledged floor stays quiet until it gets worse; everything before the ack behaves as it did."""
    HOUR = 1793743200.0   # on the hour, so T + minutes stays inside one hour key

    def at(self, K, minutes, disk=None, swap=...):
        if disk is not None: self.disk = disk
        if swap is not ...: self.swap = swap
        with mock.patch.object(lk, 'now', return_value=self.HOUR + minutes * 60):
            self.scan(K)

    def floors(self, K):
        return sum(e['kind'] == 'RESOURCE-FLOOR' for e in K.st['events'].values())

    def ack(self, K, minutes):
        (K.k / 'HANDLED').write_text('seen\n')
        t = self.HOUR + minutes * 60
        os.utime(K.k / 'HANDLED', (t, t))
        with mock.patch.object(lk, 'now', return_value=t):
            K.clear_events({})

    def test_unacked_floor_repeats_hourly_and_ack_silences_the_unchanged_value(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5); self.at(K, 3)
        self.assertEqual(self.floors(K), 1)
        self.at(K, 61)
        self.assertEqual(self.floors(K), 2)
        self.ack(K, 62)
        self.assertEqual(self.floors(K), 0)
        for minutes in (64, 121, 181, 24 * 60 + 1):
            self.at(K, minutes)
        self.assertEqual(self.floors(K), 0)

    def test_acked_floor_raises_again_only_after_a_full_gb_worse(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5); self.ack(K, 2); self.at(K, 3)
        self.at(K, 4, disk=19.6)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 5, disk=19.5)
        self.assertEqual(self.floors(K), 1)
        self.at(K, 6); self.at(K, 7)
        self.assertEqual(self.floors(K), 1)
        self.at(K, 65)   # raised again and not acked: hourly, as any unacked floor
        self.assertEqual(self.floors(K), 2)
        self.ack(K, 66); self.at(K, 67)
        self.at(K, 68, disk=18.6)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 69, disk=18.5)
        self.assertEqual(self.floors(K), 1)

    def test_floor_step_keeps_a_known_dip_from_waking_a_coordinator_on_every_reading(self):
        # keeper.log readings, 4 Nov 13:46-14:03, while one release dry run swapped: six raises at the default step
        readings = (25.6, 22.6, 17.5, 14.9, 15.4, 13.1)
        def raises(**config):
            K = self.keeper(**config); count = 0
            for i, disk in enumerate(readings):
                self.at(K, i * 3 + 1, disk=disk)
                if self.floors(K):
                    count += 1; self.ack(K, i * 3 + 2)
            return count
        self.assertEqual(raises(), 5)
        self.assertEqual(raises(floor_step_gb=5), 2)

    def test_floor_step_still_raises_as_the_disk_nears_empty(self):
        K = self.keeper(floor_step_gb=5)
        self.at(K, 1, disk=4.2); self.ack(K, 2); self.at(K, 3)
        self.at(K, 4, disk=2.0)
        self.assertEqual(self.floors(K), 1)

    def test_acked_swap_raises_again_after_a_full_gb_more_and_a_new_reason_raises_at_once(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5, swap=1.0); self.ack(K, 2); self.at(K, 3)
        self.at(K, 4, swap=21.0)
        detail = [e['detail'] for e in K.st['events'].values() if e['kind'] == 'RESOURCE-FLOOR']
        self.assertEqual(len(detail), 1)
        self.assertIn('swap used 21.0 GB', detail[0])
        self.ack(K, 5); self.at(K, 6)
        self.at(K, 7, swap=21.9)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 8, swap=22.0)
        self.assertEqual(self.floors(K), 1)

    def test_recovery_above_the_floor_resets_the_ack(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5); self.ack(K, 2); self.at(K, 3)
        self.at(K, 4, disk=35.0)
        self.at(K, 5, disk=20.5)
        self.assertEqual(self.floors(K), 1)

    def test_recovery_of_one_reason_resets_only_that_reason(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5, swap=21.0); self.ack(K, 2); self.at(K, 3)
        self.at(K, 4, swap=5.0)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 5, swap=21.0)
        self.assertEqual(self.floors(K), 1)

    def test_a_reason_no_event_reported_is_not_covered_by_the_ack(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5, swap=1.0)
        self.at(K, 2, swap=25.0)                      # same hour: no raise yet
        self.ack(K, 3); self.at(K, 4)
        self.assertEqual(self.floors(K), 1)
        self.assertIn('swap used 25.0 GB', next(iter(K.st['events'].values()))['detail'])

    def test_a_fall_no_event_reported_is_not_covered_by_the_ack(self):
        K = self.keeper()
        self.at(K, 1, disk=20.5)
        self.at(K, 2, disk=15.0)                      # same hour: no raise yet
        self.ack(K, 3); self.at(K, 4)
        self.assertEqual(self.floors(K), 1)
        self.assertIn('free disk 15.0 GB', next(iter(K.st['events'].values()))['detail'])

    def test_a_value_hovering_at_the_floor_raises_once(self):
        K = self.keeper()
        self.at(K, 1, disk=29.9); self.ack(K, 2); self.at(K, 3)
        for minutes in range(10, 200, 10):
            self.at(K, minutes, disk=30.1 if minutes % 20 else 29.9)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 201, disk=30.1); self.ack(K, 202); self.at(K, 203); self.at(K, 261, disk=29.9)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 262, disk=31.0); self.at(K, 263, disk=29.9)   # cleared by a full GB: a real new breach
        self.assertEqual(self.floors(K), 1)

    def test_an_unreadable_swap_does_not_reset_its_ack(self):
        K = self.keeper()
        self.at(K, 1, swap=21.0); self.ack(K, 2); self.at(K, 3)
        self.at(K, 4, swap=None); self.at(K, 61, swap=21.0)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 62, swap=22.0)
        self.assertEqual(self.floors(K), 1)

    def test_real_mac_floor_is_raised_and_starts_a_coordinator_until_acked(self):
        K = self.keeper(disk_floor_gb=30, swap_ceiling_gb=20)
        self.at(K, 1, disk=28.8, swap=21.5)
        detail = next(iter(K.st['events'].values()))['detail']
        self.assertIn('free disk 28.8 GB < 30 GB; swap used 21.5 GB > 20 GB', detail)
        with mock.patch.object(K, 'coordinator_live', return_value=None), mock.patch.object(lk.subprocess, 'Popen'):
            K.maybe_start_coordinator()
        self.assertEqual(K.st['coordinator']['starts'], 1)
        self.ack(K, 2); self.at(K, 3); self.at(K, 63)
        self.assertEqual(self.floors(K), 0)
        self.at(K, 64, disk=27.8)
        self.assertEqual(self.floors(K), 1)


class AlifEventsTest(unittest.TestCase):
    """The real alif keeper.json, EVENTS and state.json, read by the Mac keeper's real pull over a local ssh stand-in."""
    FIXTURES = Path(__file__).with_name('fixtures') / 'alif-keeper'
    HANDLED_AT = 1793743702   # mtime of alif's HANDLED: 22:08 UTC, after the 22:00:32 floor
    T0 = 1793743800.0

    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.alif = self.tmp / 'srv'
        for sub in ('code', 'campaign-research', 'keeper'):
            (self.alif / sub).mkdir(parents=True)
        self.alif_cfg = self.alif / 'keeper.json'
        self.alif_cfg.write_text(self.real('keeper.json'))
        self.keeper_dir = self.alif / 'keeper'
        (self.keeper_dir / 'EVENTS').write_text(self.real('EVENTS'))
        (self.keeper_dir / 'state.json').write_text(self.real('state.json'))
        (self.keeper_dir / 'HANDLED').write_text('Known: 20.5 GB unchanged\n')
        os.utime(self.keeper_dir / 'HANDLED', (self.HANDLED_AT, self.HANDLED_AT))
        self.offset = (self.keeper_dir / 'EVENTS').stat().st_size

        repo = self.tmp / 'mac' / 'repo'; repo.mkdir(parents=True)
        mac = json.loads((self.FIXTURES / 'mac-coordinator.json').read_text())
        mac['remote_events'][0]['path'] = str(self.keeper_dir / 'EVENTS')
        mac.update(repo=str(repo), campaigns=[], state=str(self.tmp / 'mac' / 'state'))
        self.mac_cfg = self.tmp / 'mac' / 'coordinator.json'
        self.mac_cfg.write_text(json.dumps(mac))
        K = lk.Keeper(self.mac_cfg)
        K.st['remote'][f'alif:{self.keeper_dir}/EVENTS'] = {'offset': self.offset}
        K.save()
        self.mac_keeper_dir = K.k

        bin_dir = self.tmp / 'bin'; bin_dir.mkdir()
        (bin_dir / 'ssh').write_text('#!/bin/sh\nwhile [ "$1" = "-o" ]; do shift 2; done\nshift\nexec sh -c "$1"\n')
        (bin_dir / 'stat').write_text('#!/bin/sh\ndate +%s\n')   # alif's GNU stat -c %Y: its heartbeat is fresh
        for tool in ('ssh', 'stat'):
            (bin_dir / tool).chmod(0o755)
        self.path = f'{bin_dir}:{os.environ["PATH"]}'
        patcher = mock.patch.dict(os.environ, {'PATH': self.path})
        patcher.start(); self.addCleanup(patcher.stop)

    def real(self, name):
        return (self.FIXTURES / name).read_text().replace('/srv/agents/skard', str(self.alif))

    def alif_tick(self, t, disk=20.5):
        K = lk.Keeper(self.alif_cfg)
        with mock.patch.object(lk, 'now', return_value=t), mock.patch.object(lk, 'ps_table', return_value={}), \
             mock.patch.object(lk, 'disk_free_gb', return_value=disk), mock.patch.object(lk, 'swap_used_gb', return_value=0.0), \
             mock.patch.object(lk, 'top_processes', return_value='1 2242M uvicorn'), \
             mock.patch.object(lk, 'largest_dirs', return_value='none'):
            K.runaways()
            K.clear_events({})
            K.maybe_start_coordinator()
            K.save()
        return K

    def mac_tick(self, t):
        K = lk.Keeper(self.mac_cfg)
        with mock.patch.object(lk, 'now', return_value=t), mock.patch.object(K, 'coordinator_live', return_value=None):
            K.clear_events(K.pull_remote())
            with mock.patch.object(lk.subprocess, 'Popen') as popen:   # only the coordinator's start; ssh is the stand-in on PATH
                K.maybe_start_coordinator()
            K.save()
        return K, popen

    def new_lines(self):
        return (self.keeper_dir / 'EVENTS').read_bytes()[self.offset:].decode()

    def cli(self, *args):
        return subprocess.run(['/usr/bin/python3', str(lk.SCRIPTS / 'lane-keeper.py'), *args], capture_output=True, text=True,
                              timeout=30, env={**os.environ, 'PATH': self.path})

    def test_configured_zero_is_silent_while_a_real_hourly_limit_still_raises(self):
        K = lk.Keeper(self.alif_cfg)
        K.event(K.k, 'JOB-FAILED', 'an actionable event on alif', key='job')
        K.save()
        self.assertEqual(json.loads(self.alif_cfg.read_text())['coordinator']['max_starts_per_day'], 0)
        K = self.alif_tick(self.T0)
        self.assertEqual([e['kind'] for e in K.st['events'].values()], ['JOB-FAILED'])
        self.assertNotIn('COORDINATOR-RATE-LIMIT', self.new_lines())

        M = lk.Keeper(self.mac_cfg)
        M.event(M.k, 'JOB-FAILED', 'an actionable event on the Mac', key='job')
        M.st['coordinator']['hour_starts'] = [self.T0 - 60] * 6
        with mock.patch.object(lk, 'now', return_value=self.T0), mock.patch.object(M, 'coordinator_live', return_value=None):
            M.maybe_start_coordinator()
        self.assertIn('COORDINATOR-RATE-LIMIT', [e['kind'] for e in M.st['events'].values()])

    def test_acked_unchanged_floor_stays_quiet_across_hours_on_both_machines(self):
        for hours in (0, 1, 2, 30):
            self.alif_tick(self.T0 + hours * 3600)
            M, popen = self.mac_tick(self.T0 + hours * 3600 + 30)
            self.assertEqual(self.new_lines(), '')
            self.assertEqual(M.st['events'], {})
            popen.assert_not_called()

    def test_worse_floor_reaches_the_mac_and_clears_through_the_printed_command(self):
        self.alif_tick(self.T0)
        self.alif_tick(self.T0 + 120, disk=19.5)
        self.assertEqual(re.findall(r'^\S+ \S+ (\S+)', self.new_lines(), re.M), ['RESOURCE-FLOOR'])

        M, popen = self.mac_tick(self.T0 + 150)
        self.assertEqual([(e['kind'], e['lane']) for e in M.st['events'].values()],
                         [('RESOURCE-FLOOR', f'alif:{self.keeper_dir}')])
        popen.assert_called_once()
        prompt = (M.k / 'coordinator-prompt.txt').read_text()
        printed = f'{lk.SCRIPTS / "lane-keeper.py"} ack alif:{self.keeper_dir} '
        self.assertIn(printed, prompt)

        refused = self.cli('ack', str(self.mac_keeper_dir), 'looked at it')
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertIn(printed, refused.stdout + refused.stderr)
        self.assertFalse((self.mac_keeper_dir / 'HANDLED').exists())

        forwarded = self.cli('ack', f'alif:{self.keeper_dir}', 'known; disk owner has it')
        self.assertEqual(forwarded.returncode, 0, forwarded.stderr)
        self.assertIn('known; disk owner has it', (self.keeper_dir / 'HANDLED').read_text())
        ack_at = self.T0 + 200
        os.utime(self.keeper_dir / 'HANDLED', (ack_at, ack_at))
        self.alif_tick(self.T0 + 240, disk=19.5)
        M, popen = self.mac_tick(self.T0 + 270)
        self.assertEqual(M.st['events'], {})
        popen.assert_not_called()

        self.alif_tick(self.T0 + 3600, disk=19.5)
        self.assertEqual(self.new_lines().count('RESOURCE-FLOOR'), 1)

    def test_real_events_lines_map_to_the_printed_ack_path_and_clear_with_alif(self):
        self.alif_tick(self.T0)
        M = lk.Keeper(self.mac_cfg)
        M.st['remote'][f'alif:{self.keeper_dir}/EVENTS'] = {'offset': 0}
        pending = M.pull_remote()
        kinds = [(e['kind'], e['lane'], e['name']) for e in M.st['events'].values()]
        floor = ('RESOURCE-FLOOR', f'alif:{self.keeper_dir}', 'alif:machine')
        rate = ('COORDINATOR-RATE-LIMIT', f'alif:{self.keeper_dir}', 'alif:coordinator')
        self.assertEqual(kinds, [floor, rate] * 3)
        self.assertIn('free disk 20.5 GB < 30 GB', next(iter(M.st['events'].values()))['detail'])
        M.save()
        refused = self.cli('ack', str(self.mac_keeper_dir), 'looked at it')
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertEqual(refused.stdout.count(f'ack alif:{self.keeper_dir} '), 1)
        M.clear_events(pending)
        self.assertEqual(M.st['events'], {})

    def test_local_ack_flag_works_in_any_position_and_names_what_it_clears(self):
        self.alif_tick(self.T0)
        self.alif_tick(self.T0 + 120, disk=19.5)
        M, _ = self.mac_tick(self.T0 + 150)
        M.event(M.k, 'RESOURCE-FLOOR', 'free disk 28.8 GB < 30 GB', key='mac-floor', name='machine')
        M.save()
        done = self.cli('ack', '--local-only', str(self.mac_keeper_dir), 'the', 'floor')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('RESOURCE-FLOOR machine', done.stdout)
        self.assertNotIn('alif', done.stdout)
        self.assertTrue((self.mac_keeper_dir / 'HANDLED').read_text().endswith(' the floor\n'))
        remote = self.cli('ack', f'alif:{self.keeper_dir}', '--local-only', 'note')
        self.assertEqual(remote.returncode, 0, remote.stderr)
        self.assertNotIn('--local-only', (self.keeper_dir / 'HANDLED').read_text())

    def test_local_ack_with_remote_events_can_be_scoped_to_this_machine_and_lanes_are_unaffected(self):
        self.alif_tick(self.T0)
        self.alif_tick(self.T0 + 120, disk=19.5)
        self.mac_tick(self.T0 + 150)
        lane = self.tmp / 'mac' / 'lane'; lane.mkdir()
        self.assertEqual(self.cli('ack', str(lane), 'lane note').returncode, 0)
        self.assertFalse((self.mac_keeper_dir / 'HANDLED').exists())

        self.assertEqual(self.cli('ack', str(self.mac_keeper_dir), 'the Mac floor').returncode, 2)
        self.assertFalse((self.mac_keeper_dir / 'HANDLED').exists())
        scoped = self.cli('ack', str(self.mac_keeper_dir), '--local-only', 'the', 'Mac', 'floor')
        self.assertEqual(scoped.returncode, 0, scoped.stderr)
        self.assertTrue((self.mac_keeper_dir / 'HANDLED').read_text().endswith(' the Mac floor\n'))


class LeaseHolderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.cfg = self.tmp / 'config.json'
        self.cfg.write_text(json.dumps({'repo': str(self.tmp / 'repo'),
                                       'state': str(self.tmp / 'state'), 'campaigns': []}))
        self.K = lk.Keeper(self.cfg)

    def holder(self, owner='coordinator-test'):
        # A real bash job takes the lease, then becomes sleep under the same pid.
        script = self.tmp / 'run.sh'
        script.write_text(shlex.join([sys.executable, str(Path(lk.__file__)), 'lease',
                                     '--config', str(self.cfg), '--owner', owner, '--minutes', '60'])
                          + '\nexec sleep 60\n')
        proc = subprocess.Popen(['bash', str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        def stop():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stderr.close()
        self.addCleanup(stop)
        deadline = time.monotonic() + 5
        while not self.K.lease() and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(.02)
        self.assertIsNotNone(self.K.lease())
        return proc

    def periodic_pass(self):
        # Exercise tick's real lease handling while isolating unrelated host operations.
        import report
        with contextlib.ExitStack() as stack:
            for name in ('update_budget', 'runaways', 'disk_hooks', 'prune_state',
                         'check_release_scope', 'released_unintegrated', 'schedule_events',
                         'capacity_event', 'clear_events', 'maybe_start_coordinator', 'notify'):
                stack.enter_context(mock.patch.object(self.K, name))
            stack.enter_context(mock.patch.object(self.K, 'lanes', return_value=[]))
            stack.enter_context(mock.patch.object(self.K, 'pull_remote', return_value=[]))
            stack.enter_context(mock.patch.object(report, 'tick'))
            self.K.tick()

    def test_dead_holder_does_not_block_approved_lanes(self):
        # 30 Nov: three dead coordinator holders delayed approved lanes 35, 44 and 26 minutes.
        proc = self.holder()
        proc.kill(); proc.wait()
        self.periodic_pass()
        self.assertIsNone(self.K.lease())
        self.assertIn(f'LEASE-ORPHAN owner=coordinator-test pid={proc.pid}',
                      (self.K.k / 'keeper.log').read_text())

    def test_live_holder_keeps_lease(self):
        proc = self.holder()
        self.assertEqual(self.K.lease()['pid'], proc.pid)
        self.periodic_pass()
        self.assertEqual(self.K.lease()['pid'], proc.pid)

    def test_old_format_lease_is_untouched_after_holder_dies(self):
        proc = self.holder()
        lease = self.K.lease()
        lease.pop('pid')
        path = self.K.k / 'LEASE'
        path.write_text(json.dumps(lease))
        before = path.read_bytes()
        proc.kill(); proc.wait()
        self.periodic_pass()
        self.assertEqual(path.read_bytes(), before)

    def test_dead_executor_keeps_lease_until_older_than_ten_minutes(self):
        campaign = self.tmp / 'campaign'
        (campaign / 'executor').mkdir(parents=True)
        self.K.cfg['campaigns'] = [str(campaign)]
        proc = self.holder('executor')
        self.assertEqual(self.K.lease()['pid'], proc.pid)
        started = time.mktime(time.strptime(self.K.lease()['set'], '%Y-%m-%d %H:%M:%S'))
        proc.kill(); proc.wait()
        with mock.patch.object(lk, 'now', return_value=started + 600):
            self.periodic_pass()
            self.assertIsNotNone(self.K.lease())
        with mock.patch.object(lk, 'now', return_value=started + 601):
            self.periodic_pass()
            self.assertIsNone(self.K.lease())
        self.assertIn(f'LEASE-ORPHAN owner=executor pid={proc.pid}',
                      (self.K.k / 'keeper.log').read_text())

    def test_live_executor_keeps_old_lease(self):
        campaign = self.tmp / 'campaign'
        (campaign / 'executor').mkdir(parents=True)
        self.K.cfg['campaigns'] = [str(campaign)]
        proc = self.holder('executor')
        with mock.patch.object(lk, 'now', return_value=lk.now() + 601):
            self.periodic_pass()
            self.assertEqual(self.K.lease()['pid'], proc.pid)

    def test_same_owner_renewal_records_new_holder(self):
        first = self.holder()
        first_pid = self.K.lease()['pid']
        first.kill(); first.wait()
        # holder() must wait for the renewed lease rather than the old file.
        self.K.release_lease()
        second = self.holder()
        self.assertNotEqual(first_pid, second.pid)
        with mock.patch.object(lk, 'lease_holder_pid', return_value=first_pid):
            self.K.set_lease('coordinator-test', 60)
        with mock.patch.object(lk, 'lease_holder_pid', return_value=second.pid):
            self.K.take_lease('coordinator-test', 60)
        self.assertEqual(self.K.lease()['pid'], second.pid)

    def test_nearest_job_or_session_ancestor_and_parent_fallback(self):
        for command in ('/bin/bash /tmp/run.sh', 'bash /tmp/drive-loop.sh job',
                        '/opt/bin/codex exec brief', '/opt/bin/claude -p brief'):
            with self.subTest(command=command), mock.patch.object(lk.os, 'getppid', return_value=100), \
                    mock.patch.object(lk.subprocess, 'run', side_effect=[
                        subprocess.CompletedProcess([], 0, '200 /bin/sh -c python lease'),
                        subprocess.CompletedProcess([], 0, '300 ' + command)]):
                self.assertEqual(lk.lease_holder_pid(), 200)
        with mock.patch.object(lk.os, 'getppid', return_value=100), \
                mock.patch.object(lk.subprocess, 'run', return_value=
                                  subprocess.CompletedProcess([], 0, '1 sleep 60')):
            self.assertEqual(lk.lease_holder_pid(), 100)

    def test_unbalanced_quotes_in_session_command_still_find_the_session(self):
        for command in ("claude -p don't stop", '/opt/bin/codex exec say "hi'):
            with self.subTest(command=command), mock.patch.object(lk.os, 'getppid', return_value=100), \
                    mock.patch.object(lk.subprocess, 'run', side_effect=[
                        subprocess.CompletedProcess([], 0, '200 /bin/zsh -c python lease'),
                        subprocess.CompletedProcess([], 0, '300 ' + command)]):
                self.assertEqual(lk.lease_holder_pid(), 200)

    def test_real_claude_process_with_apostrophe_prompt_holds_the_lease(self):
        with tempfile.TemporaryDirectory() as d:
            claude, out = Path(d) / 'claude', Path(d) / 'holder'
            probe = (f'import importlib.util,sys; s=importlib.util.spec_from_file_location("lk", {str(Path(lk.__file__))!r}); '
                     f'm=importlib.util.module_from_spec(s); s.loader.exec_module(m); '
                     f'open({str(out)!r},"w").write(str(m.lease_holder_pid()))')
            claude.write_text('#!/bin/bash\n/bin/zsh -c "$PROBE"\necho $$ > "$OUT.session"\n')
            claude.chmod(0o755)
            env = dict(os.environ, PROBE=f'/usr/bin/python3 -c {shlex.quote(probe)}', OUT=str(out))
            subprocess.run([str(claude), '-p', "Integrate the lane; don't stop"], env=env, check=True, timeout=60)
            self.assertEqual(out.read_text(), Path(str(out) + '.session').read_text().strip())



if __name__ == '__main__':
    unittest.main()
