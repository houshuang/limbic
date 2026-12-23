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


# flags b in «bjemmet», as the real program would where the ink shows h
STUB = f'''#!{sys.executable}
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
                fh.write('\\t'.join([r['page'], r['id'], 'swap', 'b', 'h', str(len(r['text'][:r['text'].index('bjem')].replace(' ', ''))), r['text']]) + '\\n')
'''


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
            (self.root / 'img' / f'{page}.png').write_bytes(page.encode())
            (self.root / 'text' / f'{page}.txt').write_text(text, encoding='utf-8')
            for model, reading in (('dan', first or PAGE), ('script/Fraktur', second or PAGE)):
                f = lc.alto_path(self.root / 'img' / f'{page}.png', model, self.root / 'out')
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

    def test_repeats_at_the_top_and_a_page_given_twice_are_reported(self):
        lines = PAGE.split('\n')
        for text in (lines[0] + '\n' + PAGE, '\n'.join(lines[:3]) + '\n' + PAGE):
            self.assertEqual([r['kind'] for r in self.report(text)['reports']], ['extra'])
        twice = self.report(PAGE + '\n' + PAGE)
        self.assertTrue(twice['reports'] or twice['not_compared'])

    def test_a_heading_the_ocr_missed_is_not_a_repeat(self):
        self.assertEqual(self.report('Plan for folkeskolen i Hamar\n' + PAGE)['reports'], [])

    def test_a_gap_that_an_unusable_second_reading_cannot_confirm_is_listed(self):
        got = self.report('\n'.join(PAGE.split('\n')[:2]), second='xq zzv kkw\nqqp wwx')
        self.assertEqual((got['reports'], got['not_compared']), ([], ['p1']))

    def test_line_numbers_count_blank_lines_at_the_top(self):
        lines = PAGE.split('\n')
        got = self.report('\n\n\n' + '\n'.join(lines[:3] + lines[2:]))['reports']
        self.assertIn(got[0]['text_line'], (6, 7))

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
            (job.root / 'text' / 'p3.txt').write_text(PAGE, encoding='utf-8')
            got = job.run()
            self.assertEqual((got['no_text_file'], got['no_image']), (['p2'], ['p3']))

    def test_every_image_type_of_the_main_script_is_taken(self):
        self.assertLessEqual({'.webp', '.gif', '.bmp', '.tif', '.jpg'}, lc.IMAGE_SUFFIXES)

    def test_a_reading_belongs_to_the_image_bytes_not_the_page_name(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a' / 'p1.png', Path(d) / 'b' / 'p1.png'
            for f in (a, b):
                f.parent.mkdir()
                f.write_bytes(str(f.parent.name).encode())
            self.assertNotEqual(lc.alto_path(a, 'dan', Path(d)), lc.alto_path(b, 'dan', Path(d)))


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

    def hits(self, has, fits, text, reading, kind='swap', fraktur=False, place=None):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'a.xml'
            f.write_text(alto(reading), encoding='utf-8')
            lines = lc.read_alto(f)[1]
        rows = {'p': lc.place(lines, text)}
        at = next(i for i, (a, b) in enumerate(zip(text, reading)) if a != b)
        at = len(text[:at].replace(' ', '')) if place is None else place
        flags = {('p', 'line_0'): [{'kind': kind, 'has': has, 'fits': fits, 'letter': str(at)}]}
        return lc.letter_hits(rows, {'p': lc.other_reading(lines, lines)}, flags, True, fraktur)

    def test_reported_only_when_ink_and_reading_name_the_same_letter(self):
        self.assertEqual(self.hits('b', 'h', self.WRONG, PAGE), {('p', 'line_0', 19): ('b', 'h')})
        self.assertEqual(self.hits('b', 'k', self.WRONG, PAGE), {})

    def test_places_are_counted_as_overlay_proof_counts_them(self):
        """It numbers pieces of type without spaces, and ff, fi, fl, ffi and ffl are one piece each."""
        right = 'De offentlige skoler skal gi elevene undervisning'
        wrong = right.replace('elevene', 'elcvene')
        self.assertEqual(self.hits('c', 'e', wrong, right, place=25), {('p', 'line_0', wrong.index('cvene')): ('c', 'e')})
        # in a word set with wide spaces the letters stand apart
        self.assertEqual(self.hits('c', 'e', wrong, right, place=26), {('p', 'line_0', wrong.index('cvene')): ('c', 'e')})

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
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {**{f'p{n}': self.WRONG if n == 2 else PAGE for n in range(1, 5)}, 'p5': ''})   # p5: no text
            stub = job.root / 'overlay-proof'
            stub.write_text(STUB)
            stub.chmod(0o755)
            got = job.run('--letters', '--overlay', str(stub))
            letters = [r for r in got['reports'] if r['check'] == 'letter']
            self.assertEqual([(r['page'], r['text_line'], r['text_has'], r['ink_fits']) for r in letters], [('p2', 1, 'b', 'h')])

    @unittest.skipIf(os.name == 'nt', 'uses a shell stub')
    def test_page_overlay_cannot_set_is_named_and_the_others_are_checked(self):
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {f'p{n}': self.WRONG if n == 2 else PAGE for n in range(1, 6)})
            stub = job.root / 'overlay-proof'
            stub.write_text(STUB.replace('mine =', "sys.exit('no line could be set') if any('p4' in x for x in a) else None\n    mine ="))
            stub.chmod(0o755)
            got = job.run('--letters', '--overlay', str(stub))
            self.assertEqual([r['page'] for r in got['reports']], ['p2'])
            self.assertEqual(got['letters_not_checked'], ['p4'])

    @unittest.skipIf(os.name == 'nt', 'uses a shell stub')
    def test_page_with_no_fitted_line_is_named_when_the_program_reports_no_error(self):
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {f'p{n}': PAGE for n in range(1, 7)})
            lc.alto_path(job.root / 'img' / 'p3.png', 'script/Fraktur', job.root / 'out').write_text(alto(''))   # no lines found
            stub = job.root / 'overlay-proof'
            stub.write_text(STUB.replace('        for r in rows:', """        for r in rows:
            if r['page'] == 'p5' or (r['page'], r['id']) == ('p6', 'line_0'):
                fh.write('\\t'.join([r['page'], r['id'], 'not set', 'why', '', '', r['text']]) + '\\n')"""))
            stub.chmod(0o755)
            got = job.run('--letters', '--overlay', str(stub))
            self.assertEqual(got['letters_not_checked'], ['p3', 'p5'])

    @unittest.skipIf(os.name == 'nt', 'uses a shell stub')
    def test_nothing_in_the_output_folder_is_deleted(self):
        with tempfile.TemporaryDirectory() as d:
            job = Job(d, {f'p{n}': PAGE for n in range(1, 5)})
            keep = job.root / 'out' / 'overlay' / 'text' / 'mine.txt'
            keep.parent.mkdir(parents=True)
            keep.write_text('x')
            stub = job.root / 'overlay-proof'
            stub.write_text(STUB)
            stub.chmod(0o755)
            job.run('--letters', '--overlay', str(stub))
            self.assertTrue(keep.exists())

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
