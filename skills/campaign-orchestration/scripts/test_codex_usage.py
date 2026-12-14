import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name('codex_usage.py')


def rollout(folder, thread, *, parent=None, task=None, model='big', tokens=(0, 0, 0)):
    source = {'subagent': {'thread_spawn': {'parent_thread_id': parent}}} if parent else 'vscode'
    lines = [dict(type='session_meta', payload=dict(id=thread, source=source, agent_path=f'/root/{task}')),
             dict(type='turn_context', payload=dict(model=model, effort='low')),
             dict(type='response_item', payload=dict(type='function_call', name='exec')),
             dict(type='event_msg', payload=dict(type='token_count', info=dict(total_token_usage=dict(
                 input_tokens=tokens[0], cached_input_tokens=tokens[1], output_tokens=tokens[2]))))]
    (folder / f'rollout-2026-12-11T00-00-0{len(list(folder.iterdir()))}-{thread}.jsonl').write_text(
        '\n'.join(json.dumps(x) for x in lines))


class Usage(unittest.TestCase):
    def run_script(self, *args):
        with tempfile.TemporaryDirectory() as home:
            day = Path(home, 'sessions/2026/12/11')
            day.mkdir(parents=True)
            rollout(day, 'parent-1')
            rollout(day, 'child-a', parent='parent-1', task='cards100', tokens=(100, 90, 5))
            rollout(day, 'child-b', parent='parent-1', task='cards200', model='small', tokens=(50, 10, 5))
            rollout(day, 'child-c', parent='other', task='cards300', tokens=(999, 0, 0))
            return subprocess.run([sys.executable, str(SCRIPT), 'parent-1', *args], capture_output=True,
                                  text=True, env=dict(os.environ, CODEX_HOME=home))

    def test_groups_own_subagents_by_family_and_model(self):
        out = json.loads(self.run_script('--json').stdout)
        self.assertEqual((out['agents'], out['inherited']), (2, 1))
        self.assertEqual([(f['family'], f['model'], f['input'], f['uncached']) for f in out['families']],
                         [('cards#', 'big', 100, 10), ('cards#', 'small', 50, 40)])

    def test_require_model_fails_when_a_subagent_inherited(self):
        self.assertEqual(self.run_script('--require-model').returncode, 1)
        self.assertEqual(self.run_script().returncode, 0)


if __name__ == '__main__':
    unittest.main()
