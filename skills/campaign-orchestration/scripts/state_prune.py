#!/usr/bin/env python3
"""Keep a campaign's INCIDENTS.md and QUEUE.md small enough to read.

    state_prune.py STATE_DIR [--keep-days 2] [--keep-entries 40] [--dry-run]

INCIDENTS.md keeps entries from the last --keep-days days, at most --keep-entries of them; older
entries move, unchanged and in order, to INCIDENTS-archive/<YYYY-MM>.md. QUEUE.md moves done
items (`- [x]`) with their continuation lines to QUEUE-DONE.md under their section heading.
The archive is written before the source is replaced, and a source that changed while it was
being read is left for the next run, so an append by a coordinator is never lost.
lane-keeper runs this every few hours (config "prune"); it can also be run by hand.
"""
import argparse, datetime as dt, os, re, sys
from pathlib import Path

MONTHS = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], 1)}
ITEM = re.compile(r'^- \[([ ~!xX])\] ')


def heading_date(heading, today):
    m = re.search(r'(\d{4})-(\d{2})-(\d{2})', heading)
    if m:
        return dt.date(*map(int, m.groups()))
    m = re.search(r'\b(\d{1,2})\.? ([A-Za-z]{3})[a-z]*\.?(?: (\d{4}))?', heading)
    if m and m.group(2).lower() in MONTHS:
        year = int(m.group(3) or today.year)
        try:
            d = dt.date(year, MONTHS[m.group(2).lower()], int(m.group(1)))
        except ValueError:
            return None
        return d.replace(year=year - 1) if not m.group(3) and d > today + dt.timedelta(days=1) else d
    return None


def split_incidents(text):
    parts = re.split(r'(?m)^(?=## )', text)
    head = parts[0] if parts and not parts[0].startswith('## ') else ''
    return head, [p for p in parts if p.startswith('## ')]


def prune_incidents(text, today, keep_days, keep_entries):
    """Return (kept text, {month: [entries]}). Undated entries count as recent."""
    head, entries = split_incidents(text)
    cutoff = today - dt.timedelta(days=keep_days)
    dated = [(heading_date(e.splitlines()[0], today), e) for e in entries]
    old = {i for i, (d, _) in enumerate(dated) if d and d < cutoff}
    recent = [i for i in range(len(dated)) if i not in old]
    if len(recent) > keep_entries:   # entries are appended, so the earliest in the file are the oldest
        old |= {i for i in recent[:len(recent) - keep_entries] if dated[i][0]}
    moved = {}
    for i in sorted(old):
        d = dated[i][0]
        moved.setdefault(f'{d:%Y-%m}', []).append(entries[i])
    kept = head + ''.join(e for i, e in enumerate(entries) if i not in old)
    return kept, moved


def prune_queue(text):
    """Return (kept text, [(section heading, item lines)]) with done items removed."""
    kept, moved, section, item = [], [], '', None
    for line in text.splitlines(keepends=True):
        if line.startswith('#'):
            section, item = line.strip(), None
            kept.append(line)
            continue
        m = ITEM.match(line)
        if m:
            item = [line] if m.group(1) in 'xX' else None
            if item:
                moved.append((section, item))
            else:
                kept.append(line)
            continue
        if item is not None and line[:1] in (' ', '\t') and line.strip():
            item.append(line)
            continue
        item = None
        kept.append(line)
    return ''.join(kept), moved


def stable_write(path, before, new_text):
    """Replace path only if it still has the content we read."""
    tmp = path.with_suffix(path.suffix + '.prune-tmp')
    tmp.write_text(new_text)
    if path.read_text() != before:   # checked again right before the swap to keep the window to microseconds
        tmp.unlink()
        return False
    os.replace(tmp, path)
    return True


def prune(state, keep_days=2, keep_entries=40, dry=False, today=None, queue=None):
    state, today = Path(state), today or dt.date.today()
    report = []
    inc = state / 'INCIDENTS.md'
    if inc.exists():
        before = inc.read_text()
        kept, moved = prune_incidents(before, today, keep_days, keep_entries)
        n = sum(len(v) for v in moved.values())
        if n and not dry and inc.read_text() != before:
            report.append('INCIDENTS.md changed while pruning; left for the next run')
            n = 0
        if n and not dry:
            arch = state / 'INCIDENTS-archive'
            arch.mkdir(exist_ok=True)
            for month, entries in moved.items():
                with open(arch / f'{month}.md', 'a') as fh:
                    fh.write(''.join(e if e.endswith('\n') else e + '\n' for e in entries))
            if not stable_write(inc, before, kept):
                report.append('INCIDENTS.md changed while pruning; left for the next run (archive may repeat entries)')
                n = 0
        if n:
            report.append(f'INCIDENTS.md: moved {n} entries to INCIDENTS-archive/, kept {len(split_incidents(kept)[1])}')
    queue = Path(queue) if queue else state / 'QUEUE.md'
    if queue.exists():
        before = queue.read_text()
        kept, moved = prune_queue(before)
        if moved and not dry:
            with open(queue.with_name('QUEUE-DONE.md'), 'a') as fh:
                fh.write(f'\n## Moved from QUEUE.md on {today:%Y-%m-%d}\n')
                for section, lines in moved:
                    fh.write(f'<!-- {section} -->\n' + ''.join(lines))
            if not stable_write(queue, before, kept):
                report.append('QUEUE.md changed while pruning; left for the next run')
                moved = []
        if moved:
            report.append(f'QUEUE.md: moved {len(moved)} done items to QUEUE-DONE.md')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('state')
    ap.add_argument('--keep-days', type=int, default=2)
    ap.add_argument('--keep-entries', type=int, default=40)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    for line in prune(a.state, a.keep_days, a.keep_entries, a.dry_run) or ['nothing to prune']:
        print(('(dry run) ' if a.dry_run else '') + line)


if __name__ == '__main__':
    sys.exit(main())
