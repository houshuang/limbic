"""Offline checks of scripts/smart_ocr.py: tokens, vote, routing and cache. No provider is called."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'skills' / 'smart-ocr' / 'scripts' / 'smart_ocr.py'
spec = importlib.util.spec_from_file_location('smart_ocr', SCRIPT)
so = importlib.util.module_from_spec(spec)
sys.modules['smart_ocr'] = so
spec.loader.exec_module(so)



def _png() -> bytes:
    """A valid 1x1 grey PNG, so load_image takes the no-scaling path whatever is installed."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\x00\x80')) + chunk(b'IEND', b''))


PNG = _png()


def gemini(text, finish='STOP'):
    return {'candidates': [{'content': {'parts': [{'text': text}]}, 'finishReason': finish}],
            'usageMetadata': {'promptTokenCount': 1000, 'candidatesTokenCount': 200}}


def openai(text):
    return {'status': 'completed', 'output': [{'content': [{'type': 'output_text', 'text': text}]}],
            'usage': {'input_tokens': 1000, 'output_tokens': 200}}


class TokenTests(unittest.TestCase):
    def test_offsets_hyphenation_leaders_and_cells(self):
        text = 'Sko-\nlen er | god\nAsbjørnsen . . . . 234'
        toks = so.tokenize(text)
        self.assertEqual([t.norm for t in toks], ['Skolen', 'er', 'god', 'Asbjørnsen', '234'])
        for t in toks:
            self.assertEqual(text[t.start:t.end], t.raw)
        self.assertEqual(toks[0].raw, 'Sko-\nlen')
        self.assertEqual(toks[2].pre, '|')
        self.assertEqual(toks[4].pre, '. . . .')

    def test_typographic_variants_fold_but_spelling_does_not(self):
        self.assertEqual(so.fold('ſkal'), 'skal')
        self.assertEqual(so.fold('„Ja“'), '"Ja"')
        self.assertEqual(so.fold('ﬁnde'), 'finde')
        self.assertNotEqual(so.fold('Aar'), so.fold('År'))
        self.assertNotEqual(so.fold('Hvad'), so.fold('hvad'))


class VoteTests(unittest.TestCase):
    def test_two_against_one_wins_and_three_way_split_is_unsure(self):
        v = so.vote({'a': 'en to tre fire', 'b': 'en to tre fem', 'c': 'en tu tre fire'})
        text, spans = so.assemble(v['pieces'])
        self.assertEqual(text, 'en to tre fire')
        self.assertEqual(spans, [])
        v = so.vote({'a': 'en to tre', 'b': 'en fo tre', 'c': 'en ho tre'})
        text, spans = so.assemble(v['pieces'])
        self.assertEqual(len(spans), 1)
        self.assertEqual(text[spans[0]['start']:spans[0]['end']], 'to')
        self.assertEqual(spans[0]['alternatives'], {'a': 'to', 'b': 'fo', 'c': 'ho'})

    def test_two_readers_cannot_outvote_each_other(self):
        v = so.vote({'a': 'en to tre', 'b': 'en fo tre'})
        self.assertEqual(len(so.assemble(v['pieces'])[1]), 1)

    def test_reader_with_columns_read_across_is_set_aside(self):
        left = 'Alfa 1 Beta 2 Gamma 3 Delta 4 Epsilon 5 Zeta 6'.split()
        right = 'Eta 7 Theta 8 Iota 9 Kappa 10 Lambda 11 My 12'.split()
        by_column = ' '.join(left + right)
        across = ' '.join(x for pair in zip(left[::2], left[1::2], right[::2], right[1::2]) for x in pair)
        v = so.vote({'a': by_column, 'b': by_column, 'c': across})
        self.assertEqual(v['dropped'], 'c')

    def test_line_breaks_survive_the_vote(self):
        v = so.vote({'a': 'Første linje\nandre linje', 'b': 'Første linje\nandre linje', 'c': 'Forste linje\nandre linje'})
        self.assertEqual(so.assemble(v['pieces'])[0], 'Første linje\nandre linje')

    def test_furniture(self):
        self.assertEqual(so.furniture('94 Alvorlige Fortællinger.\nTekst'),
                         {'running_head': 'Alvorlige Fortællinger.', 'page_number': '94'})
        self.assertEqual(so.furniture('Tekst\n— 26 —')['page_number'], '26')
        self.assertIsNone(so.furniture('31. Koll med bilen.\nTekst')['page_number'])


class RouteTests(unittest.TestCase):
    def run_pages(self, answers, argv=()):
        calls = []

        def fake_send(reader, body):
            calls.append(reader.name)
            return answers[reader.name]

        d = Path(tempfile.mkdtemp())
        (d / 'p1.png').write_bytes(PNG)
        out = d / 'out'
        with mock.patch.object(so, 'send', fake_send), mock.patch('sys.stdout'):
            code = so.main([str(d / 'p1.png'), '--out', str(out), '--cache', str(d / 'cache'), *argv])
        return code, json.loads((out / 'p1.json').read_text()), (out / 'p1.txt').read_text(), calls, d

    def test_agreeing_page_is_not_escalated(self):
        page = 'Kapittel 1\nDet var en gang'
        code, rec, text, calls, _ = self.run_pages({'flash-lite': gemini(page), 'flash': gemini(page), 'luna': openai(page)})
        self.assertEqual(code, 0)
        self.assertEqual(rec['route'], 'vote')
        self.assertEqual(text.strip(), page)
        self.assertNotIn('pro', calls)

    def test_unsure_page_goes_whole_to_pro_and_spans_point_into_its_text(self):
        answers = {'flash-lite': gemini('Det var en gang'), 'flash': gemini('Det vor en gang'),
                   'luna': openai('Det vår en gang'), 'pro': gemini('Det var en gang')}
        code, rec, text, calls, _ = self.run_pages(answers)
        self.assertEqual(rec['route'], 'escalated:pro')
        self.assertEqual(text.strip(), 'Det var en gang')
        span = rec['unsure_spans'][0]
        self.assertEqual(text[span['start']:span['end']], 'var')
        self.assertTrue(span['matches_a_cheap_reader'])

    def test_capped_answer_is_a_failed_read(self):
        page = 'Det var en gang'
        answers = {'flash-lite': gemini(page, finish='MAX_TOKENS'), 'flash': gemini(page), 'luna': openai(page),
                   'pro': gemini(page)}
        _, rec, _, _, _ = self.run_pages(answers)
        self.assertEqual(rec['readers']['flash-lite']['failure'], 'capped')
        self.assertEqual(rec['route'], 'vote')  # two readers that agree still vote

    def test_page_refused_for_copyright_keeps_the_reader_that_answered(self):
        page = 'The facts speak only when the historian calls on them'
        answers = {'flash-lite': gemini('', finish='RECITATION'), 'flash': gemini('', finish='RECITATION'),
                   'luna': openai(page), 'pro': gemini('', finish='RECITATION')}
        code, rec, text, calls, d = self.run_pages(answers)
        self.assertEqual(rec['route'], 'single-reader:luna')
        self.assertEqual(text.strip(), page)
        self.assertEqual(rec['refused_by'], ['flash-lite', 'flash', 'pro'])
        self.assertIn('pro', calls)
        self.assertEqual(code, 0)
        summary = json.loads((d / 'out' / 'summary.json').read_text())
        self.assertEqual(summary['failed'], [])
        self.assertEqual(summary['check_by_eye'], [rec['page']])

    def test_one_reader_left_by_errors_still_fails(self):
        answers = {'flash-lite': gemini('', finish='RECITATION'), 'flash': gemini('a b', finish='MAX_TOKENS'),
                   'luna': openai('a b c'), 'pro': gemini('', finish='RECITATION')}
        code, rec, _, _, _ = self.run_pages(answers)
        self.assertEqual(rec['route'], 'failed')
        self.assertEqual(code, 1)

    def test_page_two_readers_find_empty_is_blank_and_not_escalated(self):
        answers = {'flash-lite': gemini('Chapter 1 The Historian and his Facts'), 'flash': gemini(''),
                   'luna': openai(''), 'pro': gemini('should not be asked')}
        code, rec, text, calls, d = self.run_pages(answers)
        self.assertEqual(rec['route'], 'blank')
        self.assertEqual(text.strip(), '')
        self.assertNotIn('pro', calls)
        self.assertEqual(code, 0)
        summary = json.loads((d / 'out' / 'summary.json').read_text())
        self.assertEqual(summary['check_by_eye'], [rec['page']])

    def test_both_column_modes_are_reported(self):
        answers = {'flash-lite': gemini('a b c'), 'flash': gemini('a x c'), 'luna': openai('a y c'), 'pro': gemini('a b c')}
        _, rec, _, calls, d = self.run_pages(answers, ['--columns', 'both'])
        self.assertEqual(calls.count('pro'), 2)
        self.assertIn('both', rec['escalation'])
        self.assertTrue((d / 'out' / 'p1.column-rule.txt').exists())

    def test_rerun_uses_the_cache(self):
        page = 'Det var en gang'
        answers = {'flash-lite': gemini(page), 'flash': gemini(page), 'luna': openai(page)}
        _, _, _, _, d = self.run_pages(answers)
        with mock.patch.object(so, 'send', side_effect=AssertionError('called')), mock.patch('sys.stdout'):
            so.main([str(d / 'p1.png'), '--out', str(d / 'out2'), '--cache', str(d / 'cache')])
        self.assertTrue(json.loads((d / 'out2' / 'p1.json').read_text())['readers']['luna']['cache_hit'])


if __name__ == '__main__':
    unittest.main()
