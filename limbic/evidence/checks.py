"""Read-only campaign reconciliation and revision checks. No automatic corrections."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import re

from . import anchor, verify


def reconcile(expected, returned, decisions, *, assignments=None, need=1):
    """Account for a campaign by key. Lists every problem, never stops at the first.

    returned holds job IDs or (job ID, reader) pairs; need is the number of distinct readers a job
    requires. decisions holds (job ID, disposition). assignments maps a packet to its job IDs.
    A job is resolved with one expectation, enough distinct readers, no repeat by one reader and
    exactly one decision. Extra distinct readers are allowed.
    """
    jobs, readers, outcomes = Counter(expected), defaultdict(list), defaultdict(list)
    for item in returned:
        key, reader = item if isinstance(item, (tuple, list)) else (item, None)
        readers[key].append(reader)
    for key, value in decisions:
        if not value or not value.strip():
            raise ValueError("Empty decision")
        outcomes[key].append(value)
    problems, issues, totals = defaultdict(set), {}, Counter()
    for key in sorted(set(jobs) | set(readers) | set(outcomes)):
        seen, values = readers.get(key, []), outcomes.get(key, [])
        distinct = len(set(seen))
        if seen and not jobs[key]:
            problems["unexpected"].add(key)
        if len(seen) != distinct:
            problems["same_reader"].add(key)
        if jobs[key] and need > 1 and distinct < need:
            problems["short"].add(key)
        if len(values) > 1:
            problems["duplicate" if len(set(values)) == 1 else "conflict"].add(key)
        if jobs[key] == 1 and len(seen) == distinct >= need and len(values) == 1:
            totals[values[0]] += 1
        else:
            issues[key] = dict(expected=jobs[key], returned=len(seen), decisions=len(values))
    if assignments is not None:
        placed = Counter(k for keys in assignments.values() for k in set(keys))
        problems["double_assigned"] = {k for k, n in placed.items() if n > 1}
        problems["stray"] = set(placed) - set(jobs)
        problems["unassigned"] = set(jobs) - set(placed)
        for packet, keys in assignments.items():
            back = sum(k in readers for k in set(keys))
            if back < len(set(keys)):
                problems["partial" if back else "waiting"].add(packet)
    if need == 1:
        problems.pop("same_reader", None)  # already an issue; the name matters for second readings
    return dict(expected=len(jobs), returned=len(readers), resolved=sum(totals.values()),
                breakdown=dict(totals), issues=issues,
                problems={k: sorted(v) for k, v in problems.items() if v})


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


def _rows(pattern):
    """(file stem, row) for TSV with a header, JSON list or JSONL. A pattern may name many files."""
    import csv, glob, json
    from pathlib import Path
    for name in sorted(glob.glob(pattern)) or [pattern]:
        path = Path(name)
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
        elif path.suffix == ".json":
            rows = json.loads(path.read_text(encoding="utf8"))
        else:
            with open(path, encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
        for row in rows:
            yield path.stem, row


def main(argv=None):
    """One JSON answer to "where is the campaign", from the files that hold its keys."""
    import argparse, json
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--expected", required=True, help="the frozen target list")
    ap.add_argument("--assigned", help="one file per packet (the stem names the packet)")
    ap.add_argument("--returned", action="append", default=[], help="result files; repeat or use a glob")
    ap.add_argument("--decided", action="append", default=[], help="decision files, if separate from --returned")
    ap.add_argument("--key", default="key")
    ap.add_argument("--reader-field")
    ap.add_argument("--decision-field")
    ap.add_argument("--need", type=int, default=1)
    a = ap.parse_args(argv)
    back = [row for pattern in a.returned for _, row in _rows(pattern)]
    judged = [row for pattern in a.decided for _, row in _rows(pattern)] if a.decided else back
    packets = None
    if a.assigned:
        packets = defaultdict(list)
        for stem, row in _rows(a.assigned):
            packets[stem].append(row[a.key])
    result = reconcile(
        [row[a.key] for _, row in _rows(a.expected)],
        [(row[a.key], row.get(a.reader_field)) if a.reader_field else row[a.key] for row in back],
        [(row[a.key], row[a.decision_field]) for row in judged if a.decision_field and row.get(a.decision_field)],
        assignments=packets, need=a.need)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return int(bool(result["issues"] or result["problems"]))


if __name__ == "__main__":
    raise SystemExit(main())
