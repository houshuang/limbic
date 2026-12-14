"""Alignments between two witnesses: segmentation by boundary phrases and audits.

A link is an alignment record whose left and right members are pages, anchors or units.
Its cardinality is derived from the member counts, never stored.
"""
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
