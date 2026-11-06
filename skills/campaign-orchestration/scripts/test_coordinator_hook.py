import importlib.util, tempfile, unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('coordinator_hook', Path(__file__).with_name('coordinator-hook.py'))
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)


class ContextNotice(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / 'state'
        (self.state / 'keeper').mkdir(parents=True)
        hook.REG = Path(self.tmp.name) / 'reg'
        hook.REG.mkdir()
        self.reg = {'repo': self.tmp.name, 'state': str(self.state)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_headless_is_the_keeper_session(self):
        (self.state / 'keeper' / 'coordinator.session').write_text('abc\n')
        self.assertTrue(hook.headless('abc', self.reg))
        self.assertFalse(hook.headless('other', self.reg))

    def test_headless_keeps_short_handover_block_every_call(self):
        for _ in range(2):
            out = hook.context_notice('h', self.reg, 310_000, True)
            self.assertEqual(out['decision'], 'block')
            self.assertIn('2,800 characters', out['reason'])

    def test_interactive_offers_session_handoff_once_per_100k(self):
        self.assertIsNone(hook.context_notice('i', self.reg, 150_000, False))
        first = hook.context_notice('i', self.reg, 205_000, False)
        self.assertIn('session-handoff', first['hookSpecificOutput']['additionalContext'])
        self.assertIsNone(hook.context_notice('i', self.reg, 250_000, False))
        blocked = hook.context_notice('i', self.reg, 301_000, False)
        self.assertEqual(blocked['decision'], 'block')
        self.assertIn('session-handoff', blocked['reason'])
        self.assertIsNone(hook.context_notice('i', self.reg, 340_000, False))
        self.assertIsNotNone(hook.context_notice('i', self.reg, 401_000, False))

    def test_interactive_reads_legacy_empty_warned_mark(self):
        (hook.REG / 'i.warned').touch()
        self.assertIsNotNone(hook.context_notice('i', self.reg, 210_000, False))


if __name__ == '__main__':
    unittest.main()
