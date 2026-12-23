"""Offline checks of scripts/local_checks.py with made-up ALTO files and a stubbed overlay-proof."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from xml.sax.saxutils import quoteattr

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'skills' / 'smart-ocr' / 'scripts' / 'local_checks.py'
spec = importlib.util.spec_from_file_location('local_checks', SCRIPT)
lc = importlib.util.module_from_spec(spec)
sys.modules['local_checks'] = lc
spec.loader.exec_module(lc)

PAGE = '''Skolen skal hjelpe hjemmet med barnas oppdragelse
og gi dem kunnskap som de kan bruke senere i livet.
Undervisningen begynner klokken ni hver morgen,
og elevene skal møte presis med rene hender.
Læreren fører dagbok over alle forsømmelser
og sender hvert halvår beretning til skolestyret.'''


def alto(text: str) -> str:
    out = ['<alto xmlns="http://www.loc.gov/standards/alto/ns-v3#"><Layout><Page WIDTH="1000" HEIGHT="1500"><PrintSpace>']
    for n, line in enumerate(text.split('\n')):
        y, x, words = 100 + 40 * n, 100, []
        for w in line.split():
            words.append(f'<String CONTENT={quoteattr(w)} WC="0.9" HPOS="{x}" VPOS="{y}" WIDTH="{10 * len(w)}" HEIGHT="30"/>')
            x += 10 * len(w) + 10
        out.append(f'<TextLine ID="line_{n}" HPOS="100" VPOS="{y}" WIDTH="{x - 110}" HEIGHT="30">{"".join(words)}</TextLine>')
    return ''.join(out) + '</PrintSpace></Page></Layout></alto>'


class Job:
    """A folder with images, transcriptions and ready-made readings of both models."""

    def __init__(self, folder, pages, first=None, second=None):
        self.root = Path(folder)
        for name in ('img', 'text'):
            (self.root / name).mkdir()
        for page, text in pages.items():
            (self.root / 'img' / f'{page}.png').write_bytes(b'')
            (self.root / 'text' / f'{page}.txt').write_text(text, encoding='utf-8')
            for model, reading in (('dan', first or PAGE), ('script-Fraktur', second or PAGE)):
                f = self.root / 'out' / 'alto' / model / f'{page}.xml'
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(alto(reading), encoding='utf-8')

    def run(self, *extra):
        with mock.patch.object(lc.shutil, 'which', lambda p: p), contextlib.redirect_stdout(io.StringIO()):
            lc.main([str(self.root / 'img'), '--text', str(self.root / 'text'), '--out', str(self.root / 'out'),
                     '--workers', '1', *extra])
        return json.loads((self.root / 'out' / 'report.json').read_text())


class MissingTextTests(unittest.TestCase):
    def report(self, text, **readings):
        with tempfile.TemporaryDirectory() as d:
            return Job(d, {'p1': text}, **readings).run()

    def test_faithful_page_gives_no_report(self):
        self.assertEqual(self.report(PAGE)['reports'], [])

    def test_page_cut_off_after_two_lines_is_reported_in_a_one_page_document(self):
        got = self.report('\n'.join(PAGE.split('\n')[:2]))['reports']
        self.assertEqual([r['kind'] for r in got], ['missing'])
        self.assertIn('Læreren fører dagbok', got[0]['ocr_has'])
        self.assertEqual(got[0]['box'][1], 180)      # starts at the third printed line

    def test_empty_transcription_of_a_printed_page_is_reported(self):
        self.assertEqual([r['kind'] for r in self.report('')['reports']], ['missing'])

    def test_repeated_line_is_reported_with_its_line_number(self):
        lines = PAGE.split('\n')
        got = self.report('\n'.join(lines[:3] + lines[2:]))['reports']
        self.assertEqual([r['kind'] for r in got], ['extra'])
        self.assertIn(got[0]['text_line'], (3, 4))

    def test_a_gap_only_one_reading_supports_is_not_reported(self):
        lines = PAGE.split('\n')
        short = '\n'.join(lines[:2] + lines[3:])
        self.assertEqual(self.report(short, second=short)['reports'], [])
        self.assertEqual(len(self.report(short)['reports']), 1)

    def test_words_in_another_reading_order_are_not_missing(self):
        lines = PAGE.split('\n')
        self.assertEqual([r for r in self.report('\n'.join(lines[1:] + lines[:1]))['reports'] if r['kind'] == 'missing'], [])

    def test_unrelated_text_is_listed_as_not_compared(self):
        got = self.report('one two three four five six seven eight nine ten eleven twelve')
        self.assertEqual((got['not_compared'], got['reports']), (['p1'], []))

    def test_word_divided_at_a_line_end_and_long_s_are_no_difference(self):
        self.assertEqual(self.report(PAGE.replace('Undervisningen', 'Undervis-\nningen').replace('skal', 'ſkal'))['reports'], [])

    def test_measure_counts_planted_errors_and_leaves_the_text_alone(self):
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {'p1': PAGE})
            got = job.run('--measure')
            self.assertEqual(got['measured']['missing line'], {'caught': 1, 'planted': 1})
            self.assertEqual(got['measured']['repeated line'], {'caught': 1, 'planted': 1})
            self.assertEqual((job.root / 'text' / 'p1.txt').read_text(), PAGE)

    def test_image_without_a_text_file_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {'p1': PAGE, 'p2': PAGE})
            (job.root / 'text' / 'p2.txt').unlink()
            self.assertEqual(job.run()['no_text_file'], ['p2'])


class PlacingTests(unittest.TestCase):
    def lines(self, text):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'a.xml'
            f.write_text(alto(text), encoding='utf-8')
            return lc.read_alto(f)[1]

    def test_a_stray_scan_line_does_not_shift_the_rest(self):
        lines = PAGE.split('\n')
        rows = lc.place(self.lines('\n'.join(lines[:2] + ['~ .'] + lines[2:])), PAGE)
        self.assertEqual([r.number for r in rows], [1, 2, 0, 3, 4, 5, 6])

    def test_a_paragraph_on_one_line_is_divided_where_the_scan_lines_end(self):
        rows = lc.place(self.lines(PAGE), PAGE.replace('\n', ' '))
        self.assertEqual([r.text for r in rows], PAGE.split('\n'))


class LetterTests(unittest.TestCase):
    WRONG = PAGE.replace('hjemmet', 'bjemmet')

    def hits(self, has, fits, text, reading, kind='swap', fraktur=False):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'a.xml'
            f.write_text(alto(reading), encoding='utf-8')
            lines = lc.read_alto(f)[1]
        rows = {'p': lc.place(lines, text)}
        at = next(i for i, (a, b) in enumerate(zip(text, reading)) if a != b)
        flags = {('p', 'line_0'): [{'kind': kind, 'has': has, 'fits': fits, 'letter': str(at)}]}
        return lc.letter_hits(rows, {'p': lc.other_reading(lines, lines)}, flags, True, fraktur)

    def test_reported_only_when_ink_and_reading_name_the_same_letter(self):
        self.assertEqual(self.hits('b', 'h', self.WRONG, PAGE), {('p', 'line_0', 19): ('b', 'h')})
        self.assertEqual(self.hits('b', 'k', self.WRONG, PAGE), {})

    def test_long_s_and_i_j_are_left_out_only_in_fraktur(self):
        for has, fits in (('s', 'f'), ('I', 'J'), ('J', 'I')):
            text = PAGE.replace('hjemmet', has + 'jemmet')
            reading = PAGE.replace('hjemmet', fits + 'jemmet')
            self.assertEqual(self.hits(has, fits, text, reading, fraktur=True), {})
            self.assertEqual(len(self.hits(has, fits, text, reading)), 1)

    def test_a_lost_stroke_or_dots_on_o_is_not_reported_but_the_reverse_is(self):
        text, reading = PAGE.replace('hjemmet', 'øjemmet'), PAGE.replace('hjemmet', 'ojemmet')
        self.assertEqual(self.hits('ø', 'o', text, reading), {})
        self.assertEqual(len(self.hits('o', 'ø', reading, text)), 1)

    @unittest.skipIf(os.name == 'nt', 'uses a shell stub')
    def test_letter_run_from_start_to_report(self):
        """The stub flags b on line_0 of every page it is given, as the real program would where the ink shows h."""
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {**{f'p{n}': self.WRONG if n == 2 else PAGE for n in range(1, 5)}, 'p5': ''})   # p5: no text
            stub = job.root / 'overlay-proof'
            stub.write_text(f'''#!{sys.executable}
import json, pathlib, sys
a = sys.argv[1:]
rows = [json.loads(l) for l in open(a[a.index('--rulings') + 1], encoding='utf-8')]
if a[0] == 'check':
    out = pathlib.Path(a[a.index('--out') + 1]); out.mkdir()
    mine = {{pathlib.Path(x).stem for x in a if x.endswith('.png')}}
    with open(out / 'flags.tsv', 'w', encoding='utf-8') as fh:
        fh.write('page\\tline\\tkind\\thas\\tfits\\tletter\\ttext\\n')
        for r in rows:
            if r['page'] in mine and 'bjem' in r['text']:
                fh.write('\\t'.join([r['page'], r['id'], 'swap', 'b', 'h', str(r['text'].index('bjem')), r['text']]) + '\\n')
''')
            stub.chmod(0o755)
            got = job.run('--letters', '--overlay', str(stub))
            letters = [r for r in got['reports'] if r['check'] == 'letter']
            self.assertEqual([(r['page'], r['text_line'], r['text_has'], r['ink_fits']) for r in letters], [('p2', 1, 'b', 'h')])

    @unittest.skipIf(os.name == 'nt', 'uses a shell stub')
    def test_failed_letter_run_keeps_the_text_reports_and_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {**{f'p{n}': PAGE for n in range(1, 5)}, 'p5': ''})
            stub = job.root / 'overlay-proof'
            stub.write_text('#!/bin/sh\necho no type >&2\nexit 1\n')
            stub.chmod(0o755)
            got = job.run('--letters', '--overlay', str(stub))
            self.assertEqual([r['page'] for r in got['reports']], ['p5'])
            self.assertIn('no type', got['letters_skipped'])

    def test_too_few_pages_to_learn_the_type_is_said(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn('fewer than 4', Job(d, {'p1': PAGE}).run('--letters', '--overlay', 'x')['letters_skipped'])


if __name__ == '__main__':
    unittest.main()
