"""Read a lane REVIEW.md verdict; exit 0 only for an approval.

Batch scripts each carried an awk reader and skipped approved lanes three times
on 24 Nov 2026 (INCIDENTS 05:22, 07:10, 10:55). Formats in use: «## Verdict»
then a line, «## VERDICT: APPROVE», «**Verdict: APPROVE.**». A line that only
mentions a verdict («preflight verdict PASS») is not one. Unknown means refuse.
"""
import re
import sys

_HEAD = re.compile(r'^(#+\s*)?\**\s*verdict\b', re.I)
_STRIP = re.compile(r'^(#+\s*)?\**\s*verdict\s*[:\-—]?\s*', re.I)
_REFUSE = ('NOT APPROVE', 'REQUEST', 'REJECT', 'CHANGES')
# The verdict must open with the approval: «APPROVE static implementation;
# validation remains pending» and «HOLD …; approve a new head» are refusals.
_APPROVE = re.compile(r'^\**\s*APPROVED?\b(\s+AFTER\s+\w+\s+MUST-FIX(ES)?)?\s*(\*\*|\.|\(|$)', re.I)


def verdict(text):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip().strip('*').strip()
        if _HEAD.match(s):
            rest = _STRIP.sub('', s).strip(' *.')
            return rest or next((x.strip() for x in lines[i + 1:] if x.strip()), '')
    return ''


def approved(v):
    u = v.upper()
    return bool(_APPROVE.match(v.strip())) and not any(k in u for k in _REFUSE)


def main(argv):
    try:
        text = open(argv[1], encoding='utf-8').read()
    except (OSError, IndexError, UnicodeDecodeError):
        return 1
    return 0 if approved(verdict(text)) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
