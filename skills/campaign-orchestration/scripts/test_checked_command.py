"""Regressions for the 10–11 December stalled integration commands."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import checked_command as checked


class CheckedCommandTests(unittest.TestCase):
    def test_failed_step_is_not_masked_by_trailing_echo(self):
        # Captain's refused dry run reported exit 0 after a trailing echo.
        code = subprocess.run([sys.executable, checked.__file__, 'bash', '-c',
                               'false; echo finished'], capture_output=True).returncode
        self.assertEqual(code, 1)

    def test_refuses_self_matching_process_wait_loop_before_execution(self):
        # The shell's own argv contains the pgrep pattern, so this never ends.
        with self.assertRaisesRegex(ValueError, 'pgrep'):
            checked.prepare(['bash', '-c', 'until ! pgrep -f "target"; do sleep 2; done'])

    def test_pipeline_failure_survives_logging_and_handled_failure_stays_valid(self):
        for source, expected in [('false | cat; echo finished', 1),
                                 ('if false; then exit 9; else echo handled; fi', 0)]:
            with self.subTest(source=source):
                result = subprocess.run([sys.executable, checked.__file__, 'bash', '-c', source],
                                        capture_output=True)
                self.assertEqual(result.returncode, expected)

    def test_script_file_is_checked_and_runs_fail_fast(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / 'step.sh'
            script.write_text('false\necho finished\n')
            result = subprocess.run([sys.executable, checked.__file__, 'bash', str(script)],
                                    capture_output=True)
            self.assertEqual(result.returncode, 1)
            script.write_text('while pgrep -af target; do sleep 2; done')
            with self.assertRaisesRegex(ValueError, 'pgrep'):
                checked.prepare(['bash', str(script)])

    def test_pid_wait_and_non_loop_lookup_remain_valid(self):
        checked.prepare(['bash', '-lc', 'while kill -0 123; do sleep 2; done'])
        checked.prepare(['bash', '-c', 'pgrep -f target'])
        checked.prepare(['bash', '-c', 'while kill -0 123; do sleep 2; done; pgrep -f target'])
        self.assertEqual(checked.prepare(['python3', 'driver.py']), ['python3', 'driver.py'])

    def test_prepared_argv_preserves_quotes_and_literal_shell_text(self):
        import json
        argv = [sys.executable, '-c', 'import json, sys; print(json.dumps(sys.argv[1:]))',
                "spaces ' dollar $(literal)\nand newline"]
        prepared = subprocess.run([sys.executable, checked.__file__, '--prepare', *argv],
                                  capture_output=True, text=True, check=True).stdout.strip()
        result = subprocess.run(['bash', '-c', 'eval "set -- $1"; exec "$@"', 'test', prepared],
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), argv[3:])


if __name__ == '__main__':
    unittest.main()
