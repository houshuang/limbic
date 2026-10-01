"""Portable-package and helper checks; these do not measure OCR accuracy."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / 'skills' / 'smart-ocr'
HELPER = SKILL / 'scripts' / 'ocr_diff.py'
spec = importlib.util.spec_from_file_location('ocr_diff', HELPER)
diff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diff)


class PortableSkillTests(unittest.TestCase):
    def test_links_resolve_without_project_or_machine_paths(self):
        for path in SKILL.rglob('*'):
            self.assertFalse(path.is_symlink(), str(path))
            if path.suffix in {'.md', '.py', '.yaml'}:
                text = path.read_text(encoding='utf-8')
                self.assertNotIn('/Users/', text, str(path))
                self.assertNotIn('docs/research/', text, str(path))
                self.assertNotIn('Bookifier', text, str(path))
                for target in re.findall(r'\]\(([^)]+)\)', text):
                    if '://' not in target:
                        resolved = (path.parent / target.split('#')[0]).resolve()
                        self.assertTrue(resolved.is_relative_to(SKILL.resolve()))
                        self.assertTrue(resolved.is_file(), str(resolved))

    def test_chat_metadata_and_archive_root(self):
        text = (SKILL / 'SKILL.md').read_text()
        description = re.search(r'^description: (.+)$', text, re.MULTILINE).group(1)
        self.assertLessEqual(len(description), 200)
        self.assertTrue(text.startswith('---\nname: smart-ocr\n'))
        # Chat import must retain the enclosing skill folder, not flatten files.
        archive = ROOT / 'dist' / 'smart-ocr.zip'
        if archive.exists():
            import zipfile
            with zipfile.ZipFile(archive) as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
                self.assertIn('smart-ocr/SKILL.md', names)
                expected = {'smart-ocr/' + p.relative_to(SKILL).as_posix()
                            for p in SKILL.rglob('*') if p.is_file()}
                self.assertEqual(names, expected)
                for p in SKILL.rglob('*'):
                    if p.is_file():
                        self.assertEqual(zf.read('smart-ocr/' + p.relative_to(SKILL).as_posix()),
                                         p.read_bytes())

    def test_literal_unicode_is_not_normalized(self):
        old = '1ste Classe\nOpga\næ\n'.encode()
        new = '1fte Classe\nOpgа\næ\n'.encode()  # Last a is Cyrillic.
        report = diff.compare(old, new)
        self.assertFalse(report['identical_bytes'])
        self.assertEqual(report['reference_sha256'], hashlib.sha256(old).hexdigest())
        self.assertIn('Opgа\n', report['hunks'][0]['candidate'])
        composed = 'é'.encode()
        decomposed = 'e\u0301'.encode()
        self.assertFalse(diff.compare(composed, decomposed)['identical_bytes'])

    def test_long_reflow_is_bounded_and_disclosed(self):
        report = diff.compare(b'a' * 4000, b'b' * 5000,
                              max_excerpt_chars=50, max_report_text_chars=60)
        hunk = report['hunks'][0]
        retained = sum(len(s) for side in ('reference', 'candidate') for s in hunk[side])
        self.assertEqual(retained, 60)
        self.assertEqual(hunk['reference_total_characters'], 4000)
        self.assertEqual(hunk['candidate_omitted_characters'], 4990)
        self.assertEqual(hunk['candidate_line_slice'], [0, 1])

    def test_rejects_unbounded_or_invalid_input(self):
        with self.assertRaises(ValueError):
            diff.compare(b'a' * 100001, b'')
        with self.assertRaises(ValueError):
            diff.compare(b'a\n' * 2001, b'')
        with self.assertRaises(UnicodeError):
            diff.compare(b'\xff', b'')

    def test_cli_preserves_inputs_and_prior_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            old, new, output = (base / name for name in ('raw.txt', 'reading.txt', 'diff.json'))
            old.write_text('3die Classe\n', encoding='utf-8')
            new.write_text('gbie Classe\n', encoding='utf-8')
            command = [sys.executable, '-B', str(HELPER), str(old), str(new), '--output']
            result = subprocess.run(command + [str(output)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = output.read_bytes()
            self.assertEqual(json.loads(receipt)['total_hunks'], 1)
            for protected in (old, new, output):
                before = protected.read_bytes()
                result = subprocess.run(command + [str(protected)], capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(protected.read_bytes(), before)
            self.assertEqual(output.read_bytes(), receipt)


if __name__ == '__main__':
    unittest.main()
