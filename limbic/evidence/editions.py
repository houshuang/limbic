"""Alignments between two witnesses: segmentation by boundary phrases and audits.

A link is an alignment record whose left and right members are pages, anchors or units.
Its cardinality is derived from the member counts, never stored.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from statistics import median

from . import anchor, locate


def segment(texts, order, starts, end):
    """Anchors per segment, running across pages in reading order.

    starts holds (page, phrase) for each segment's first words; a segment stops before the next
    one starts. The last stops after end's phrase, or at the end of its page when the phrase is None.
    """
    pos = {page: i for i, page in enumerate(order)}

    def point(page, phrase, inclusive=False):
        if phrase is None:
            return pos[page], len(texts[page])
        start, stop = locate(texts[page], phrase)
        return pos[page], stop if inclusive else start

    bounds = [point(*s) for s in starts] + [point(*end, inclusive=True)]
    out = []
    for (pa, sa), (pb, sb) in zip(bounds, bounds[1:]):
        if (pa, sa) >= (pb, sb):
            raise ValueError(f"Segment at {order[pa]} starts after it ends")
        spans = []
        for i in range(pa, pb + 1):
            text = texts[order[i]]
            start, stop = sa if i == pa else 0, sb if i == pb else len(text)
            if text[start:stop].strip():
                spans.append(anchor(order[i], text, start, stop))
        out.append(spans)
    return out


def cardinality(link):
    """"1:1", "1:n", "n:1", "n:n", "0:1", "1:0" and so on, from the member counts."""
    def count(members):
        return "0" if not members else "1" if len(members) == 1 else "n"
    return count(link["left"]) + ":" + count(link["right"])


def _shape_ok(kind, left, right):
    if kind == "added":
        return not left and right > 0
    if kind == "removed":
        return left > 0 and not right
    if kind == "split":
        return left == 1 and right > 1
    if kind == "merged":
        return left > 1 and right == 1
    if kind in ("parallel", "rewritten", "moved"):
        return left > 0 and right > 0
    return left + right > 0


def _name(link, i):
    return link.get("id", i)


def _monotone(values):
    """Indices of one longest non-decreasing subsequence."""
    tails, ends, prev = [], [], []
    for i, v in enumerate(values):
        j = bisect_right(tails, v)
        prev.append(ends[j - 1] if j else None)
        if j == len(tails):
            tails.append(v)
            ends.append(i)
        else:
            tails[j], ends[j] = v, i
    keep, i = set(), ends[-1] if ends else None
    while i is not None:
        keep.add(i)
        i = prev[i]
    return keep


def audit(links, left_order, right_order, units=None, *, coarse=12):
    """Findings {code, severity, link or member} for a set of links between two witnesses.

    Errors: duplicate_member (in two links), unaligned_member (in no link), cardinality_mismatch
    (the kind does not fit the member counts, such as added with left members). Review:
    out_of_order (outside the longest run of links in order on both witnesses; kind moved is
    exempt), kind_mismatch (equal counts pairing different unit kinds), coarse (a side with at
    least `coarse` members). units maps or lists unit records with a kind.
    """
    if isinstance(units, list):
        units = {u["id"]: u for u in units}
    units = units or {}
    lpos = {m: i for i, m in enumerate(left_order)}
    rpos = {m: i for i, m in enumerate(right_order)}
    found, owners, order = [], defaultdict(list), []
    for i, link in enumerate(links):
        name, left, right, kind = _name(link, i), link["left"], link["right"], link.get("kind")
        for m in dict.fromkeys(left + right):
            owners[m].append(name)
        if not _shape_ok(kind, len(left), len(right)):
            found.append(dict(code="cardinality_mismatch", severity="error", link=name,
                              detail=f"{kind} with {cardinality(link)}"))
        if left and len(left) == len(right) and kind != "moved" and all(m in units for m in left + right):
            a, b = [[units[m].get("kind") for m in side] for side in (left, right)]
            if a != b:
                found.append(dict(code="kind_mismatch", severity="review", link=name, detail=f"{a} / {b}"))
        if max(len(left), len(right)) >= coarse:
            found.append(dict(code="coarse", severity="review", link=name, detail=cardinality(link)))
        l, r = [lpos[m] for m in left if m in lpos], [rpos[m] for m in right if m in rpos]
        if kind != "moved" and l and r:
            order.append((min(l), min(r), name))
    order.sort(key=lambda x: (x[0], x[1]))
    keep = _monotone([r for _, r, _ in order])
    found += [dict(code="out_of_order", severity="review", link=name)
              for i, (_, _, name) in enumerate(order) if i not in keep]
    found += [dict(code="duplicate_member", severity="error", member=m, links=names)
              for m, names in owners.items() if len(names) > 1]
    found += [dict(code="unaligned_member", severity="error", member=m)
              for m in list(left_order) + list(right_order) if m not in owners]
    return found


def length_outliers(links, text_of, *, minimum=40, low=None, high=None, spread=2.2):
    """1:1 links whose right/left length ratio falls outside a band.

    Without low and high, the band is the median ratio of the measured links divided and
    multiplied by spread. Links whose left text is shorter than minimum are not measured.
    """
    measured = []
    for i, link in enumerate(links):
        if cardinality(link) != "1:1":
            continue
        a, b = text_of(link["left"][0]) or "", text_of(link["right"][0]) or ""
        if len(a) >= minimum and b:
            measured.append((len(b) / len(a), _name(link, i)))
    if not measured:
        return []
    mid = median(r for r, _ in measured)
    low = mid / spread if low is None else low
    high = mid * spread if high is None else high
    return [dict(code="length_ratio", severity="review", link=name, ratio=round(r, 3),
                 band=[round(low, 3), round(high, 3)]) for r, name in measured if not low <= r <= high]


def speaker_prompts(links, *, floor=3):
    """(speaker table, prompts). A prompt names a right-hand speaker paired once with a left-hand
    speaker whose dominant counterpart occurs at least floor times. Prompts are for review only."""
    table, pairs = defaultdict(Counter), defaultdict(list)
    for i, link in enumerate(links):
        a, b = link.get("speaker_left"), link.get("speaker_right")
        if a and b:
            table[a][b] += 1
            pairs[a, b].append(_name(link, i))
    prompts = []
    for a, counts in sorted(table.items()):
        dominant, n = counts.most_common(1)[0]
        if len(counts) < 2 or n < floor:
            continue
        prompts += [dict(code="speaker_mapping", severity="review", speaker_left=a, dominant=dominant,
                         dominant_count=n, singleton=b, links=pairs[a, b])
                    for b, c in sorted(counts.items()) if b != dominant and c == 1]
    return {a: dict(sorted(c.items())) for a, c in sorted(table.items())}, prompts
