"""Read-only campaign reconciliation and revision checks. No automatic corrections."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import re

from . import anchor, verify


def reconcile(expected, returned, decisions):
    """Preserve multiplicity. Each decision is (job ID, disposition)."""
    jobs, answers, outcomes = Counter(expected), Counter(returned), defaultdict(list)
    for key, value in decisions:
        if not value or not value.strip():
            raise ValueError("Empty decision")
        outcomes[key].append(value)
    all_ids = set(jobs) | set(answers) | set(outcomes)
    issues = {}
    totals = Counter()
    for key in sorted(all_ids):
        counts = jobs[key], answers[key], len(outcomes.get(key, ()))
        if counts != (1, 1, 1):
            issues[key] = dict(zip(("expected", "returned", "decisions"), counts))
        else:
            totals[outcomes[key][0]] += 1
    return dict(expected=len(jobs), returned=len(answers), resolved=sum(totals.values()),
                breakdown=dict(totals), issues=issues)


def _numbers(text, printed):
    """Ignore a known folio only when it stands alone at the page boundary."""
    printed = str(printed).strip() if printed is not None else ""
    body = text.strip()
    start = len(text) - len(text.lstrip())
    if printed:
        lines = body.splitlines(keepends=True)
        if lines and lines[0].strip() == printed:
            start += len(lines.pop(0))
        if lines and lines[-1].strip() == printed:
            lines.pop()
        body = "".join(lines)
    return [(m.group(), start + m.start(), start + m.end())
            for m in re.finditer(r"\d+(?:[.,:/–-]\d+)*", body)]


def number_disputes(left, right, *, left_printed=None, right_printed=None):
    """Ordered differences with raw offsets. Flags prompt inspection, never pick a winner."""
    a, b = _numbers(left, left_printed), _numbers(right, right_printed)
    matcher = SequenceMatcher(None, [n[0] for n in a], [n[0] for n in b], autojunk=False)
    return [dict(kind=op, left=a[i:j], right=b[k:m])
            for op, i, j, k, m in matcher.get_opcodes() if op != "equal"]


def relocate(span, before, after):
    """Propose an exact new binding only when both versions have one occurrence."""
    if not verify(span, before):
        raise ValueError("Old anchor fails replay")
    if before == after:
        return dict(status="unchanged", anchor=span)
    q = span["quote"]
    start = after.find(q)
    if start < 0:
        return dict(status="missing")
    if before.find(q) != before.rfind(q) or start != after.rfind(q):
        return dict(status="ambiguous")
    # Old offsets, regions and image verification belong only to the prior version.
    return dict(status="candidate", anchor=anchor(span["page"], after, start, start+len(q)))


def matching_context(left, right, change, words=2):
    """Prioritize one-for-one substitutions beside the same words on either side."""
    if words < 1:
        raise ValueError("Expected positive word count")
    if len(change["left"]) != 1 or len(change["right"]) != 1:
        return False

    def nearby(text, token):
        _, start, end = token
        before = re.findall(r"\w+", text[:start].casefold())[-words:]
        after = re.findall(r"\w+", text[end:].casefold())[:words]
        return before, after

    return any(len(a) == words and a == b and all(w.isalpha() for w in a)
               for a, b in zip(nearby(left, change["left"][0]),
                               nearby(right, change["right"][0])))
