import datetime as dt, tempfile, unittest
from pathlib import Path
from unittest import mock
import state_prune as sp

TODAY = dt.date(2026, 11, 6)
INC = """# Incidents

Preamble stays.

## 2026-10-31 01:19 old ISO entry
body a

## 2026-11-02T12:47:10+01:00 — old T entry
body b

## 1 November 2026 12:32 — old long-month entry
body c

## 5 Nov 09:10 recent short entry
body d

## Undated note
body e
"""
QUEUE = """# Queue

## P0 · Books
- [~] **Open item** → lane a-1
  continuation of open
- [x] **Done item** commit abc
  done continuation
- [!] **Blocked** : waits on X

## P1 · Later
- [X] **Done later**
- [ ] **Not started**
"""


class Prune(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Path(self.tmp.name)
        (self.s / 'INCIDENTS.md').write_text(INC)
        (self.s / 'QUEUE.md').write_text(QUEUE)

    def tearDown(self):
        self.tmp.cleanup()

    def test_heading_dates(self):
        self.assertEqual(sp.heading_date('## 4 Nov 16:28 x', TODAY), dt.date(2026, 11, 4))
        self.assertEqual(sp.heading_date('## 30 Dec 10:00 x', dt.date(2027, 1, 2)), dt.date(2026, 12, 30))
        self.assertIsNone(sp.heading_date('## Undated note', TODAY))

    def test_incidents_move_old_keep_recent_and_undated_lose_nothing(self):
        sp.prune(self.s, keep_days=2, today=TODAY)
        kept = (self.s / 'INCIDENTS.md').read_text()
        self.assertIn('Preamble stays.', kept)
        self.assertIn('recent short entry', kept)
        self.assertIn('Undated note', kept)
        self.assertNotIn('old ISO entry', kept)
        oct_ = (self.s / 'INCIDENTS-archive/2026-10.md').read_text()
        nov = (self.s / 'INCIDENTS-archive/2026-11.md').read_text()
        self.assertIn('body a', oct_)
        self.assertIn('old T entry', nov)
        self.assertIn('old long-month entry', nov)
        _, before = sp.split_incidents(INC)
        _, after = sp.split_incidents(kept + oct_ + nov)
        self.assertEqual(sorted(e.strip() for e in before), sorted(e.strip() for e in after))

    def test_entry_cap_moves_oldest_dated(self):
        text = '# I\n' + ''.join(f'## 2026-11-06 0{i}:00 e{i}\nb\n' for i in range(5))
        kept, moved = sp.prune_incidents(text, TODAY, 2, 3)
        self.assertEqual(len(sp.split_incidents(kept)[1]), 3)
        self.assertIn('e0', moved['2026-11'][0])

    def test_queue_moves_done_items_with_continuations(self):
        sp.prune(self.s, today=TODAY)
        q = (self.s / 'QUEUE.md').read_text()
        done = (self.s / 'QUEUE-DONE.md').read_text()
        self.assertNotIn('Done item', q)
        self.assertNotIn('done continuation', q)
        self.assertNotIn('Done later', q)
        self.assertIn('continuation of open', q)
        self.assertIn('## P1 · Later', q)
        self.assertIn('Not started', q)
        self.assertIn('done continuation', done)
        self.assertIn('<!-- ## P1 · Later -->', done)

    def test_source_changed_during_prune_is_left_alone(self):
        real = sp.stable_write
        def racing(path, before, new):
            path.write_text(before + '\n## 6 Nov 12:00 appended meanwhile\nnew\n')
            return real(path, before, new)
        with mock.patch.object(sp, 'stable_write', racing):
            report = sp.prune(self.s, today=TODAY)
        self.assertIn('appended meanwhile', (self.s / 'INCIDENTS.md').read_text())
        self.assertTrue(any('changed while pruning' in r for r in report))

    def test_dry_run_writes_nothing(self):
        sp.prune(self.s, dry=True, today=TODAY)
        self.assertEqual((self.s / 'INCIDENTS.md').read_text(), INC)
        self.assertFalse((self.s / 'INCIDENTS-archive').exists())
        self.assertFalse((self.s / 'QUEUE-DONE.md').exists())


if __name__ == '__main__':
    unittest.main()
