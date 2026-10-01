#!/usr/bin/env python3
"""Write bounded literal line differences. Baseline agreement is NOT accuracy."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path


def bounded_lines(lines, limit):
    output = []
    remaining = limit
    for line in lines:
        if remaining <= 0:
            break
        output.append(line[:remaining])
        remaining -= len(output[-1])
    total = sum(map(len, lines))
    retained = sum(map(len, output))
    return output, total, total - retained


def compare(reference_bytes, candidate_bytes, max_hunks=20, max_chars=100000,
            max_excerpt_chars=1000, max_report_text_chars=8000):
    reference = reference_bytes.decode('utf-8')
    candidate = candidate_bytes.decode('utf-8')
    if len(reference) > max_chars or len(candidate) > max_chars:
        raise ValueError('Input exceeds limit: compare bounded source regions instead.')
    old = reference.splitlines(keepends=True)
    new = candidate.splitlines(keepends=True)
    if len(old) > 2000 or len(new) > 2000:
        raise ValueError('Too many lines: compare bounded page/region transcripts instead.')
    changes = []
    for tag, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != 'equal':
            changes.append({'operation': tag, 'reference_line_slice': [a, b],
                            'candidate_line_slice': [c, d],
                            'reference': old[a:b], 'candidate': new[c:d]})
    retained_changes = changes[:max_hunks]
    remaining = max_report_text_chars
    for hunk in retained_changes:
        for side in ('reference', 'candidate'):
            excerpt, total, omitted = bounded_lines(hunk[side], min(max_excerpt_chars, remaining))
            hunk[side] = excerpt
            hunk[side + '_total_characters'] = total
            hunk[side + '_omitted_characters'] = omitted
            remaining -= total - omitted
    return {'method': 'literal UTF-8 line diff; no normalization or accuracy measurement',
            'reference_sha256': hashlib.sha256(reference_bytes).hexdigest(),
            'candidate_sha256': hashlib.sha256(candidate_bytes).hexdigest(),
            'identical_bytes': reference_bytes == candidate_bytes,
            'reference_lines': len(old), 'candidate_lines': len(new),
            'line_indices': 'zero-based, end-exclusive; no image coordinates',
            'excerpt_note': 'Line ranges describe full changes; text may be truncated. Check omitted-character fields.',
            'total_hunks': len(changes), 'omitted_hunks': max(0, len(changes) - max_hunks),
            'hunks': retained_changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New private report path')
    parser.add_argument('--max-hunks', type=int, default=20)
    parser.add_argument('--max-excerpt-chars', type=int, default=1000)
    parser.add_argument('--max-report-text-chars', type=int, default=8000)
    args = parser.parse_args()
    if min(args.max_hunks, args.max_excerpt_chars, args.max_report_text_chars) < 1:
        parser.error('Report limits must be positive')
    try:
        report = compare(args.reference.read_bytes(), args.candidate.read_bytes(), args.max_hunks,
                         max_excerpt_chars=args.max_excerpt_chars,
                         max_report_text_chars=args.max_report_text_chars)
        # Exclusive creation also prevents overwriting either input or a prior receipt.
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(2, str(exc) + '\n')
    print('Wrote ' + str(args.output))


if __name__ == '__main__':
    main()
