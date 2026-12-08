"""Run: python3 skills/campaign-orchestration/scripts/test_launch_budget_gate.py

Fixtures in fixtures/launch-gate/ are real: budget.json is ~/.agents/budget.json, codex-held-session.line is a Codex
session-log line with the weekly window at 100 %, budget-status.txt is `budget.py status` from the same morning.
Reset times are shifted to the future so the fixtures do not expire.
"""
import importlib.util, json, os, subprocess, sys, tempfile, time, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
FX = HERE / 'fixtures/launch-gate'
sys.path.insert(0, str(HERE))
import budget  # noqa: E402

spec = importlib.util.spec_from_file_location('lane_keeper', HERE / 'lane-keeper.py')
lk = importlib.util.module_from_spec(spec); sys.modules['lane_keeper'] = lk; spec.loader.exec_module(lk)


class Home:
    """A fake machine: policy file, Codex session log, Claude stream log, hold dir, campaign with one brief."""
    def __init__(self, tmp, codex_used=100.0, claude_used=0.11):
        self.root = Path(tmp)
        future = time.time() + 2 * 86400
        pol = json.loads((FX / 'budget.json').read_text())
        pol['claude_logs'] = [str(self.root / 'claude-*.log')]
        pol['autonomy_until'] = time.time() + 86400
        self.policy = self.root / 'budget.json'; self.policy.write_text(json.dumps(pol))
        line = json.loads((FX / 'codex-held-session.line').read_text())
        line['payload']['rate_limits']['primary'].update(used_percent=codex_used, resets_at=future)
        line['timestamp'] = time.strftime('%Y-%m-%dT%H:%M:%S.000Z', time.gmtime())
        d = self.root / 'codex/sessions/2026/11/08'; d.mkdir(parents=True)
        (d / 'rollout.jsonl').write_text(json.dumps(line) + '\n')
        self.set_claude(claude_used)
        self.future = future
        self.holds = self.root / 'holds'; self.holds.mkdir()
        self.C = self.root / 'campaign'; (self.C / 'briefs').mkdir(parents=True); (self.C / 'briefs/lane.md').write_text('brief')
        self.bin = self.root / 'bin'; self.bin.mkdir()
        for name in ('claude', 'codex'):
            f = self.bin / name; f.write_text('#!/bin/sh\nexit 0\n'); f.chmod(0o755)
        self.limits = self.root / 'limits.json'; self.limits.write_text(json.dumps({'disk_free_gib': 30, 'memory_pressure_max': 1}))
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}', 'AGENTS_BUDGET': str(self.policy),
                    'AGENTS_BUDGET_DIR': str(self.holds), 'CODEX_HOME': str(self.root / 'codex'),
                    'CAMPAIGN_DIR': str(self.C), 'LANE_LIMITS_FILE': str(self.limits), 'REPO': str(self.root), 'ALLOW_UNWATCHED': '1'}

    def set_claude(self, used):
        ev = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "unifiedWindows": {
            "seven_day": {"utilization": used, "resetsAt": time.time() + 3 * 86400, "status": "allowed"}}}}
        (self.root / 'claude-1.log').write_text(json.dumps(ev) + '\n')

    def launch(self, model, **extra):
        return subprocess.run(['/bin/bash', str(HERE / 'launch.sh'), 'lane', model], env={**self.env, **extra},
                              capture_output=True, text=True, timeout=20)

    def no_session_state(self):
        lane = self.C / 'lane'
        return not any((lane / n).exists() for n in ('session-at', 'PROMPT.txt', 'pid'))


class LaunchGateTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.h = Home(t.name)

    def test_codex_launch_refused_when_weekly_window_is_full(self):
        r = self.h.launch('gpt-6.1-sol')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn('codex 100% used', r.stderr)
        self.assertNotIn('launched', r.stdout)
        self.assertTrue(self.h.no_session_state())

    def test_claude_launch_refused_over_line_and_allowed_below(self):
        self.h.set_claude(0.85)   # the line is 80 (ceiling, reserve 20)
        r = self.h.launch('sonnet')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn('claude', r.stderr); self.assertIn('line', r.stderr)
        self.assertTrue(self.h.no_session_state())
        self.h.set_claude(0.11)
        r = self.h.launch('sonnet')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('launched lane', r.stdout)
        self.assertIn('At least 30 GiB free disk', (self.h.C / 'lane/PROMPT.txt').read_text())

    def test_lane_capacity_quotes_the_lane_command_and_keeps_heavy_floor(self):
        policy = self.h.root / 'project limits.json'
        policy.write_text(json.dumps(dict(disk_free_gib=32, lane_disk_free_gib=14, memory_pressure_max=2)))
        (self.h.root / '.coordinator.json').write_text(json.dumps({
            'capacity': {'limits_tier': 'lane', 'limits_file': str(policy)}}))
        r = self.h.launch('sonnet')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        prompt = (self.h.C / 'lane/PROMPT.txt').read_text()
        self.assertIn('At least 14 GiB', prompt)
        self.assertIn("check --tier lane --file '" + str(policy) + "'", prompt)
        self.assertIn('At least 32 GiB', prompt)
        self.assertIn("check --file '" + str(policy) + "'", prompt)

    def test_override_launches_and_is_logged_in_lane_folder(self):
        r = self.h.launch('gpt-6.1-sol', ALLOW_OVER_BUDGET='1')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        log = (self.h.C / 'lane/budget-override.log').read_text()
        self.assertIn('ALLOW_OVER_BUDGET=1', log); self.assertIn('codex 100% used', log)
        self.assertEqual(len(log.splitlines()), 1)   # the session guard re-runs launch.sh; one launch, one line

    def test_keeper_hold_file_refuses_where_usage_logs_are_unreadable(self):
        (self.h.root / 'codex/sessions/2026/11/08/rollout.jsonl').unlink()
        (self.h.holds / 'HOLD-codex').write_text('codex 100% used, pacing line 40%\n')
        r = self.h.launch('gpt-6.1-sol')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn('pacing line 40%', r.stderr)

    def test_hold_file_alone_refuses_on_a_machine_without_policy_or_logs(self):   # alif
        self.h.policy.unlink()
        (self.h.holds / 'HOLD-codex').write_text('codex 100% used, pacing line 40%\n')
        r = self.h.launch('gpt-6.1-sol')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn('pacing line 40%', r.stderr)

    def test_stale_hold_file_does_not_block_when_usage_data_says_ok(self):
        (self.h.holds / 'HOLD-claude').write_text('claude 99% used\n')
        r = self.h.launch('sonnet')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_no_policy_and_no_hold_means_no_budget(self):
        self.h.policy.unlink()
        r = self.h.launch('gpt-6.1-sol')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_status_fixture_has_the_shape_the_gate_parses(self):
        text = (FX / 'budget-status.txt').read_text()
        self.assertRegex(text, r'(?m)^codex: HOLD: codex 100% used')
        self.assertRegex(text, r'(?m)^claude: OK: ')


class CapacityHeldTest(unittest.TestCase):
    def keeper(self, tmp, codex_used, claude_used):
        h = Home(tmp, codex_used, claude_used)
        (h.root / 'repo').mkdir(); (h.root / 'state').mkdir()
        q = h.root / 'state/QUEUE.md'; q.write_text('- [ ] next job\n- [ ] another\n')
        cfg = h.root / 'c.json'
        cfg.write_text(json.dumps({'repo': str(h.root / 'repo'), 'campaigns': [], 'state': str(h.root / 'state'),
                                   'budget': {'enabled': True, 'hold_dir': str(h.holds)},
                                   'capacity': {'queue': str(q), 'target_lanes': 4, 'every_minutes': 0}}))
        saved = {k: getattr(budget, k) for k in ('POLICY', 'HOLD_DIR', 'CODEX_HOME')}
        budget.POLICY, budget.HOLD_DIR, budget.CODEX_HOME = h.policy, h.holds, h.root / 'codex'
        self.addCleanup(lambda: [setattr(budget, k, v) for k, v in saved.items()])
        K = lk.Keeper(cfg); K.dry = True
        return K

    def kinds(self, K):
        return [e['kind'] for e in K.st['events'].values()]

    def test_no_idle_capacity_while_every_engine_is_held_and_one_line_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            K = self.keeper(tmp, codex_used=100.0, claude_used=0.85)
            for _ in range(5):
                K.update_budget(); K.capacity_event()
            self.assertNotIn('IDLE-CAPACITY', self.kinds(K))
            self.assertEqual(self.kinds(K).count('CAPACITY-HELD'), 1)
            K.gates['claude'] = (True, 'ok')   # capacity returns: IDLE-CAPACITY resumes, and a later hold reports again
            K.capacity_event()
            self.assertIn('IDLE-CAPACITY', self.kinds(K))
            K.st['events'].clear()   # the event key is per second; a real flap is minutes apart
            K.gates['claude'] = (False, 'over')
            K.capacity_event()
            self.assertEqual(self.kinds(K), ['CAPACITY-HELD'])

    def test_idle_capacity_still_fires_when_one_engine_can_take_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            K = self.keeper(tmp, codex_used=100.0, claude_used=0.11)
            K.update_budget(); K.capacity_event()
            self.assertIn('IDLE-CAPACITY', self.kinds(K))
            self.assertNotIn('CAPACITY-HELD', self.kinds(K))


if __name__ == '__main__':
    unittest.main()
