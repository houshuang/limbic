"""Offline reproductions of the 8 Dec wave1a/wave1d review-request gap.

Use the real campaign/name + registry.path + worktree/state layout; no live
campaign files or repository state are read by these tests.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

S = Path(__file__).resolve().parent


class SessionCopies(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.name = 'wave1a-fb770-fb767-regression-api-20261207'
        self.lane = self.root / 'campaign-20261023' / self.name
        self.lane.mkdir(parents=True)
        self.worktree = self.root / 'skard/.claude/worktrees' / self.name
        self.state = self.worktree / 'state'
        self.state.mkdir(parents=True)
        self.registry = self.root / '.agents/lanes'
        self.registry.mkdir(parents=True)
        self.record = self.registry / (self.name + '.json')
        self.record.write_text(json.dumps({'path': str(self.worktree),
                                          'branch': 'sh/' + self.name}))
        self.env = {**os.environ, 'LANE_REGISTRY_DIR': str(self.registry)}

    def marker(self, folder, name, text, stamp=1000000000):
        path = folder / name
        path.write_text(text)
        os.utime(path, (stamp, stamp))
        return path

    def run_session(self, command=None, mode='session'):
        return subprocess.run([sys.executable, str(S / 'deliverables.py'), mode,
                               str(self.lane), '--', *(command or ['/usr/bin/true'])],
                              env=self.env, capture_output=True, text=True, timeout=15)

    def test_session_copies_markers_before_contract_check(self):
        names = ['REVIEW-REQUEST.md', 'DONE.md', 'READY-1.md', 'READY-final.md']
        for name in names:
            self.marker(self.state, name, 'worktree ' + name)
        self.marker(self.state, 'private.md', 'not a deliverable')
        (self.lane / 'EXPECTS').write_text(json.dumps({'files': names}))
        result = self.run_session()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in names:
            self.assertEqual((self.lane / name).read_text(), 'worktree ' + name)
            self.assertEqual((self.lane / name).stat().st_mtime_ns,
                             (self.state / name).stat().st_mtime_ns)
        self.assertFalse((self.lane / 'private.md').exists())

    def test_newer_and_equal_campaign_copies_survive(self):
        for name, stamp in [('REVIEW-REQUEST.md', 1000000001), ('DONE.md', 1000000000)]:
            self.marker(self.state, name, 'old worktree')
            self.marker(self.lane, name, 'campaign', stamp)
        result = self.run_session()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ['REVIEW-REQUEST.md', 'DONE.md']:
            self.assertEqual((self.lane / name).read_text(), 'campaign')

    def test_older_campaign_copy_is_replaced(self):
        self.marker(self.state, 'REVIEW-REQUEST.md', 'new request', 1000000001)
        self.marker(self.lane, 'REVIEW-REQUEST.md', 'old request')
        result = self.run_session()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.lane / 'REVIEW-REQUEST.md').read_text(), 'new request')

    def test_failed_session_also_delivers_review_request(self):
        self.marker(self.state, 'REVIEW-REQUEST.md', 'review failed checks')
        result = self.run_session(['/usr/bin/false'])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue((self.lane / 'REVIEW-REQUEST.md').exists())
        self.assertEqual((self.lane / 'SESSION-EXIT').read_text(), '1\n')

    def test_unregistered_generic_lane_still_works(self):
        self.record.unlink()
        self.assertEqual(self.run_session().returncode, 0)

    def test_removed_worktree_still_works(self):
        self.record.write_text(json.dumps({'path': str(self.root / 'removed')}))
        self.assertEqual(self.run_session().returncode, 0)

    def test_wave1d_request_written_during_session_is_delivered(self):
        self.name = 'wave1d-fb784-fb619-person-index-perf-20261207'
        self.lane = self.lane.parent / self.name
        self.lane.mkdir()
        worktree = self.worktree.parent / self.name
        state = worktree / 'state'
        state.mkdir(parents=True)
        (self.registry / (self.name + '.json')).write_text(json.dumps({
            'path': str(worktree), 'branch': 'sh/' + self.name}))
        command = [sys.executable, '-c',
                   'from pathlib import Path; import sys; Path(sys.argv[1]).write_text("review me")',
                   str(state / 'REVIEW-REQUEST.md')]
        result = self.run_session(command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.lane / 'REVIEW-REQUEST.md').read_text(), 'review me')

    def test_non_session_run_does_not_copy(self):
        self.marker(self.state, 'DONE.md', 'worktree')
        self.assertEqual(self.run_session(mode='run').returncode, 0)
        self.assertFalse((self.lane / 'DONE.md').exists())

    def test_invalid_record_is_reported_with_session_exit(self):
        self.record.write_text('{broken')
        result = self.run_session()
        self.assertEqual(result.returncode, 65)
        self.assertIn('deliverable copy failed', result.stderr)
        self.assertEqual((self.lane / 'SESSION-EXIT').read_text(), '65\n')


if __name__ == '__main__':
    unittest.main()
