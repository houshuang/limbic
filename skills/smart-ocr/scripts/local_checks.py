#!/usr/bin/env python3
"""Check finished transcriptions against the scans with free local tools. Reports places to look at; changes no text.

    local_checks.py PAGES_OR_FOLDER --text TEXT_DIR --out OUT_DIR [--models dan,script/Fraktur]
                    [--letters [--overlay PATH]] [--measure] [--workers N]

Missing text (always): two Tesseract models read each page. A gap or a repeat in the transcription is reported
only when both readings support it.

Wrong letters (--letters): overlay-proof learns the document's own type and fits each letter of the transcription
to the ink. A letter is reported only when that fit and a Tesseract reading name the same other letter. This needs
several pages in one typeface, and https://github.com/johnhboyer-sys/OCR-overlay-proof installed.

--measure also plants known errors in a copy of the text and counts how many each check catches on this document.

Standard library only, plus the tesseract program.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import functools
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".gif", ".bmp"}     # as smart_ocr.py
PAIR = 0.45        # a scan line and a text line less alike than this are left unpaired
LEARN_PAGES = 8
MIN_LETTER_PAGES = 4


def ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


@functools.lru_cache(maxsize=1_000_000)
def like(a: str, b: str) -> bool:
    if a == b:
        return True
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return m.real_quick_ratio() >= .6 and m.quick_ratio() >= .6 and m.ratio() >= .6


def is_table(line: str) -> bool:
    return "|" in line or ".." in line or ". ." in line


# ---------------------------------------------------------------- Tesseract

class Word(NamedTuple):
    text: str
    conf: float
    box: tuple[int, int, int, int]


class Line(NamedTuple):
    id: str
    box: tuple[int, int, int, int]
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def _box(el) -> tuple[int, int, int, int]:
    x, y, w, h = (int(float(el.get(k, 0))) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    return x, y, x + w, y + h


def read_alto(path: Path) -> tuple[int, list[Line]]:
    """The page width and the lines of an ALTO file."""
    root = ElementTree.parse(path).getroot()
    local = lambda el: el.tag.rsplit("}", 1)[-1]
    width, lines = 0, []
    for el in root.iter():
        if local(el) == "Page":
            width = int(float(el.get("WIDTH", 0)))
        elif local(el) == "TextLine":
            words = [Word(s.get("CONTENT", ""), float(s.get("WC") or 0), _box(s)) for s in el if local(s) == "String"]
            if words:
                lines.append(Line(el.get("ID", ""), _box(el), words))
    return width, lines


def alto_path(image: Path, model: str, out: Path) -> Path:
    """Where the reading of these image bytes is kept."""
    digest = hashlib.sha256(image.read_bytes()).hexdigest()[:12]
    return out / "alto" / model.replace("/", "-") / f"{image.stem}-{digest}.xml"


def tesseract(image: Path, model: str, out: Path) -> Path:
    """Read one page with one model; a finished reading is kept."""
    target = alto_path(image, model, out)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    done = subprocess.run(["tesseract", str(image), str(part), "-l", model, "alto"], capture_output=True, text=True,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    made = part.with_name(part.name + ".xml")
    if done.returncode or not made.exists():
        raise RuntimeError(f"tesseract failed on {image.name} with {model}: {done.stderr.strip()[-300:]}")
    made.replace(target)
    return target


# ---------------------------------------------------------------- missing and repeated text

class Tok(NamedTuple):
    norm: str
    conf: float
    raw: str
    where: tuple            # the boxes of an OCR word, the line numbers of a transcribed one


def norm(word: str) -> str:
    word = unicodedata.normalize("NFC", word.replace("ſ", "s")).lower()
    return "".join(c for c in word if c.isalnum())


def join(lines: list[list[tuple[str, float, tuple]]]) -> list[Tok]:
    """The words of a page, with words divided at a line end put together."""
    out: list = []
    for ws in lines:
        ws = [w for w in ws if w[0].strip()]
        if out and ws and out[-1][0].endswith("-") and ws[0][0][:1].islower():
            a, b = out.pop(), ws[0]
            out.append((a[0][:-1] + b[0], min(a[1], b[1]), a[2] + b[2]))
            ws = ws[1:]
        out += ws
    return [Tok(norm(w), c, w, at) for w, c, at in out if norm(w)]


def text_words(text: str) -> list[Tok]:
    return join([[(w, 1., (n,)) for w in line.split()] for n, line in enumerate(text.split("\n"), 1)])


def ocr_words(width: int, lines: list[Line], crop: bool = True) -> list[Tok]:
    """The words of an OCR reading; `crop` leaves out slivers of the facing page at the scan's edges."""
    rows = [l.words for l in lines]
    long = [r for r in rows if len(r) >= 5]
    if long and crop:
        left = sorted(r[0].box[0] for r in long)[len(long) // 4]
        right = sorted(r[-1].box[2] for r in long)[(3 * len(long)) // 4]
        lefts, rights = [], []
        for r in long:          # a wide gap near an edge is the gutter
            for a, b in zip(r, r[1:]):
                if b.box[0] - a.box[2] > 1.3 * max(a.box[3] - a.box[1], b.box[3] - b.box[1]):
                    if b.box[0] > .8 * width:
                        rights.append(b.box[0])
                    if a.box[2] < .2 * width:
                        lefts.append(a.box[2])
        if len(rights) >= 3:
            right = min(right, sorted(rights)[len(rights) // 4] - 5)
        if len(lefts) >= 3:
            left = max(left, sorted(lefts)[(3 * len(lefts)) // 4] + 5)
        pad = .015 * width
        rows = [[w for w in r if w.box[0] < right + pad and w.box[2] > left - pad] for r in rows]
    return join([[(w.text.replace("ſ", "s"), w.conf, (w.box,)) for w in r] for r in rows])


def align_words(a: list[Tok], b: list[Tok]) -> list[tuple[int, int]]:
    """Pair two word lists in order; equal words first, similar words next."""
    n, m = len(a), len(b)
    A, B = [x.norm for x in a], [x.norm for x in b]
    prev, back = [0] * (m + 1), []
    for i in range(1, n + 1):
        cur, step, x = [0] * (m + 1), bytearray(m + 1), A[i - 1]
        for j in range(1, m + 1):
            up, left, y = prev[j], cur[j - 1], B[j - 1]
            best, k = (up, 2) if up >= left else (left, 1)
            diag = prev[j - 1]
            if diag + 2 >= best:
                s = 2 if x == y else 1 if diag + 1 >= best and like(x, y) else -9
                if diag + s >= best:
                    best, k = diag + s, 3
            cur[j], step[j] = best, k
        back.append(step)
        prev = cur
    pairs, i, j = [], n, m
    while i and j:
        k = back[i - 1][j]
        if k == 3:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif k == 2:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


class Gap(NamedTuple):
    kind: str               # "missing" or "extra"
    ocr: str                # what the OCR has there
    text: str               # what the transcription has there
    after: str              # the transcribed words just before
    at: int                 # index of the last transcribed word before the place
    where: tuple


def repeated(T: list[Tok], i: int, j: int) -> bool:
    """Whether words at the very top or foot also stand elsewhere on the page; else they may be a heading the OCR missed."""
    elsewhere = Counter(w.norm for w in T[:i] + T[j:])
    return j - i >= 3 and sum((Counter(w.norm for w in T[i:j]) & elsewhere).values()) >= .8 * (j - i)


def gaps(T: list[Tok], O: list[Tok], vocab: Counter) -> list[Gap] | None:
    """Places where one side has words the other lacks; None when the page cannot be compared."""
    pairs = align_words(T, O)
    if len(pairs) < .5 * len(T):
        return None
    raw = lambda ws: " ".join(w.raw for w in ws)
    out, ends = [], [(-1, -1), *pairs, (len(T), len(O))]
    for (a, b), (c, d) in zip(ends, ends[1:]):
        t, o = T[a + 1:c], O[b + 1:d]
        if not t and not o:
            continue
        ts, os_ = "".join(w.norm for w in t), "".join(w.norm for w in o)
        if ts and os_ and ratio(ts, os_) > .5:          # the same words, divided differently
            continue
        near = "".join(w.norm for w in T[max(0, a - 1):c + 2])
        real = [w for w in o if w.conf >= .6 and len(w.norm) > 1 and vocab[w.norm] >= 2]
        lost = [w for w in real if not w.norm.isdigit() and w.norm not in near]
        after = raw(T[max(0, a - 3):a + 1])
        if (lost and len(lost) >= .5 * len(o) and len(o) - len(t) >= 1) or (len(real) >= 3 and len(o) - len(t) >= 3):
            out.append(Gap("missing", raw(o), raw(t), after, a, sum((w.where for w in o), ())))
        elif len(t) >= 2 and len(o) <= len(t) // 3 and ((a >= 0 and c < len(T)) or repeated(T, a + 1, c)):
            out.append(Gap("extra", raw(o), raw(t), after, a, sum((w.where for w in t), ())))
    return out


def confirmed(text: str, first: list[Tok], second: list[Tok], uncropped: list[Tok], vocab: Counter) -> list[Gap] | None:
    """Gaps against the better reading that the other reading also supports; None when that cannot be told."""
    T = text_words(text)
    found = gaps(T, first, vocab)
    if found is None:
        return None
    gaps2, gaps_full = gaps(T, second, vocab), None
    if gaps2 is None and (found or len(first) - len(T) >= 5):      # something may be missing and nothing can confirm it
        return None
    if not found:
        return []
    pairs = align_words(T, first)
    used, paired = {j for _, j in pairs}, {i for i, _ in pairs}
    used2 = {j for _, j in align_words(T, second)}
    loose1 = [w.norm for j, w in enumerate(first) if j not in used]
    loose2 = [w.norm for j, w in enumerate(second) if j not in used2]
    unpaired = ["" if i in paired else w.norm for i, w in enumerate(T)]
    has = lambda w, words: any(like(w, x) for x in words)
    words = lambda s: [norm(q) for q in s.split() if len(norm(q)) > 1]

    def moved(ws):          # the words stand elsewhere in the transcription: another reading order
        n = len(ws)
        for i in range(max(1, len(unpaired) - n + 1)) if n >= 3 else ():
            window = unpaired[i:i + n + 3]
            if any(window) and sum(q in window or has(q, [z for z in window if len(z) > 3]) for q in ws) >= .6 * n:
                return True
        return False

    out = []
    for g in found:
        if g.kind == "missing":
            ws = words(g.ocr)
            known = [q for q in ws if vocab[q] >= 2 and q.isalpha()]
            if moved(ws) or not known or len(known) < .6 * len(ws):
                continue
            there = [norm(q) for y in gaps2 if y.kind == "missing" and abs(y.at - g.at) <= 2 for q in y.ocr.split()]
            both = [q for q in known if has(q, there)]
            if len(both) < .5 * len(known) or max(map(len, both)) < 2:
                continue
        else:
            ws = [q for q in words(g.text) if q.isalpha()]
            if len(ws) < 2:
                continue
            if gaps_full is None:
                gaps_full = gaps(T, uncropped, vocab) or []
            if not any(y.kind == "extra" and abs(y.at - g.at) <= 2 for y in gaps_full):
                continue
            if sum(has(q, loose1) or has(q, loose2) for q in ws) > .34 * len(ws):
                continue
        out.append(g)
    return out


def plant_words(text: str, rng: random.Random):
    """Copies of a page with one known fault each: (kind, text)."""
    lines = text.split("\n")
    ok = [i for i, l in enumerate(lines) if len(l) >= 40 and "|" not in l and ".." not in l]
    if len(ok) < 4:
        return
    for kind, n in (("one missing word", 1), ("missing line", 0), ("two missing words", 2), ("repeated line", 0)):
        i = rng.choice(ok)
        if kind == "missing line":
            new = lines[:i] + lines[i + 1:]
        elif kind == "repeated line":
            new = lines[:i + 1] + lines[i:]
        else:
            w = lines[i].split()
            at = [k for k in range(1, len(w) - n) if all(len(norm(x)) > 1 and x[-1] != "-" for x in w[k:k + n])]
            if not at:
                continue
            k = rng.choice(at)
            new = lines[:i] + [" ".join(w[:k] + w[k + n:])] + lines[i + 1:]
        yield kind, "\n".join(new)


def check_words(job) -> dict:
    """One page (picklable, for the process pool)."""
    name, text, alto1, alto2, vocab, measure = job
    p1, p2 = read_alto(alto1), read_alto(alto2)
    first, second, full = ocr_words(*p1), ocr_words(*p2), ocr_words(*p1, crop=False)
    # a word both models read on this page is a real word, however short the document
    vocab = vocab + Counter({w: 2 for w in {x.norm for x in first} & {x.norm for x in second}})
    found, planted = confirmed(text, first, second, full, vocab), []
    if found is None:
        return {"page": name, "compared": False, "reports": [], "planted": []}
    if measure:
        base = {(g.kind, g.ocr, g.text) for g in found}
        for kind, new in plant_words(text, random.Random(f"{measure}:{name}")):
            got = confirmed(new, first, second, full, vocab)
            planted.append((kind, any((g.kind, g.ocr, g.text) not in base for g in got or [])))
    reports = []
    for g in found:
        r = {"check": "text", "page": name, "kind": g.kind, "after": g.after, "text_has": g.text, "ocr_has": g.ocr}
        if g.kind == "missing" and g.where:
            x0, y0, x1, y1 = zip(*g.where)
            r["box"] = [min(x0), min(y0), max(x1), max(y1)]
        elif g.where:
            r["text_line"] = g.where[0]
        reports.append(r)
    return {"page": name, "compared": True, "reports": reports, "planted": planted}


# ---------------------------------------------------------------- transcription lines on scan lines

def resplit(ocr: list[str], text: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Break a transcribed line that runs over several printed lines where the scan's lines end."""
    widths = sorted(len(o) for o in ocr if len(o) > 25)
    if not widths:
        return text
    width, out, start = widths[len(widths) // 2], [], 0
    for n, s in text:
        if len(s) <= 1.25 * width or "|" in s or "...." in s or ". . ." in s:
            out.append((n, s))
            continue
        i = max(range(start, len(ocr)), key=lambda k: ratio(ocr[k], s[:len(ocr[k])]) if len(ocr[k]) > 15 else 0, default=None)
        rest = s
        while rest and i is not None and i < len(ocr):
            o = ocr[i]
            i += 1
            if len(o) < 4:
                continue
            cuts = range(max(1, len(o) - 12), min(len(rest), len(o) + 12) + 1)
            # inside a word only where the scan's line ends in a hyphen
            cuts = [c for c in cuts if c == len(rest) or rest[c] == " " or rest[c - 1] in " -" or o.rstrip()[-1:] == "-"]
            if not cuts:
                continue
            piece = lambda c: rest[:c].rstrip() + ("-" if c < len(rest) and rest[c] != " " and rest[c - 1] not in " -" else "")
            c = max(cuts, key=lambda c: ratio(o, piece(c)))
            if ratio(o, piece(c)) < .6:
                continue
            out.append((n, piece(c)))
            rest, start = rest[c:].lstrip(), i
        if rest:
            out.append((n, rest))
    return out


def match_lines(ocr: list[str], text: list[str]) -> list[tuple[int, int]]:
    """Pair scan lines with transcribed lines over the whole page, so one stray line shifts nothing."""
    n, m = len(ocr), len(text)
    S, B = [[0.] * (m + 1) for _ in range(n + 1)], [[1] + [2] * m] + [[1] * (m + 1) for _ in range(n)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = ratio(ocr[i - 1], text[j - 1])
            S[i][j], B[i][j] = max((S[i - 1][j - 1] + s - PAIR if s >= PAIR else -1e9, 0), (S[i - 1][j], 1), (S[i][j - 1], 2))
    pairs, i, j = [], n, m
    while i and j:
        b = B[i][j]
        if b == 0:
            pairs.append((i - 1, j - 1))
        i, j = i - (b != 2), j - (b != 1)
    return pairs[::-1]


class Row(NamedTuple):
    line: Line
    text: str               # the transcription of this scan line, "" when none fits
    number: int             # its line number in the transcription


def place(lines: list[Line], text: str) -> list[Row]:
    seq = sorted(lines, key=lambda l: ((l.box[1] + l.box[3]) / 2, l.box[0]))
    ocr = [l.text for l in seq]
    rows = [(n, unicodedata.normalize("NFC", s)) for n, s in enumerate(text.split("\n"), 1) if s.strip()]
    rows = resplit(ocr, rows)
    got = dict(match_lines(ocr, [s for _, s in rows]))
    return [Row(l, rows[got[i]][1], rows[got[i]][0]) if i in got else Row(l, "", 0) for i, l in enumerate(seq)]


def other_reading(lines: list[Line], others: list[Line]) -> dict[str, str]:
    """For each line of one OCR reading, the text of the line at the same height in another."""
    out = {}
    for l in lines:
        overlap = lambda o: min(l.box[3], o.box[3]) - max(l.box[1], o.box[1])
        best = max(others, key=lambda o: overlap(o) + .001 * (min(l.box[2], o.box[2]) - max(l.box[0], o.box[0])), default=None)
        if best and overlap(best) > .5 * (l.box[3] - l.box[1]):
            out[l.id] = best.text.replace("ſ", "s")
    return out


# ---------------------------------------------------------------- wrong letters

def other_letters(text: str, ocr: str) -> dict[int, set[str]]:
    """For each place in the text, the letters an OCR line has there instead."""
    out = {}
    for op, a, b, c, d in difflib.SequenceMatcher(None, text, ocr, autojunk=False).get_opcodes():
        slack = (d - c) - (b - a)
        if op != "replace" or abs(slack) > 3:
            continue
        for q in range(b - a):
            here = {x for x in ocr[c + max(0, min(q, q + slack)):c + min(d - c, max(q, q + slack) + 1)] if x.isalpha()}
            if here and text[a + q].isalpha():
                out[a + q] = here
    return out


LIGATURES = ("ffi", "ffl", "ff", "fi", "fl")


def places(text: str, n: int) -> list[int]:
    """Where overlay-proof's piece of type number `n` can stand in the line. It counts without spaces, and takes a
    ligature as one piece except in a word set with wide spaces, which its flags do not tell."""
    found = []
    for ligatures in (True, False):
        i = count = 0
        while i < len(text):
            piece = next((g for g in LIGATURES if ligatures and text.startswith(g, i)), text[i])
            if not text[i].isspace() and not unicodedata.combining(text[i]):
                if count == n and i not in found:
                    found.append(i)
                count += 1
            i += len(piece)
    return found


# differences that never held up on the scans: a thin stroke or dots lost from the ink, and Fraktur's long s and I/J
LOST_STROKE = {("ø", "o"), ("ö", "o"), ("Ø", "O"), ("Ö", "O")}
FRAKTUR_ALIKE = {("s", "f"), ("I", "J"), ("J", "I")}


def letter_hits(rows, second, flags, use_first: bool, fraktur: bool) -> dict[tuple, tuple[str, str]]:
    """{(page, line id, place in the line): (letter, letter in the ink)}. `rows`: page -> [Row]; `second`: page ->
    {line id: reading}; `flags`: (page, line id) -> overlay-proof's flags; `use_first`: which reading is better."""
    hits = {}
    for page, placed in rows.items():
        for row in placed:
            t = row.text
            if not t or is_table(t):
                continue
            readings = [row.line.text.replace("ſ", "s"), second[page].get(row.line.id, "")]
            others = [other_letters(t, r) if r and ratio(t, r) > .6 else None for r in readings]
            main = others[0 if use_first else 1] or {}
            for f in flags.get((page, row.line.id), []):
                c, at = f["has"], [i for i in places(t, int(f["letter"] or 0)) if t[i] == f["has"]]
                if not c.isalpha() or not at:
                    continue
                i = next((i for i in at if i in main), at[0])
                if f["kind"] == "swap" and f["fits"] in main.get(i, ()):
                    if (c, f["fits"]) not in LOST_STROKE and not (fraktur and (c, f["fits"]) in FRAKTUR_ALIKE):
                        hits[page, row.line.id, i] = (c, f["fits"])
                elif f["kind"] == "unseen" and None not in others:      # a letter never learned: both readings must agree
                    both = others[0].get(i, set()) & others[1].get(i, set())
                    if both:
                        hits[page, row.line.id, i] = (c, "/".join(sorted(both)))
    return hits


# letters that OCR engines and reading models confuse
SWAPS = {"e": "c", "c": "e", "t": "f", "f": "t", "n": "u", "u": "n", "a": "o", "o": "a", "i": "l", "l": "i", "h": "b", "b": "h",
         "s": "a", "r": "t", "ø": "o", "æ": "a", "v": "y", "g": "q", "d": "a", "m": "n", "k": "h"}


def plant_letters(texts: dict[str, str], rng: random.Random) -> tuple[dict[str, str], list[dict]]:
    """Swap one letter in every sixth long line. Returns the new texts and what was planted."""
    lines = {p: t.split("\n") for p, t in sorted(texts.items())}
    pool = [(p, i) for p, ls in lines.items() for i, l in enumerate(ls) if len(l) >= 40 and not is_table(l)]
    rng.shuffle(pool)
    kinds, key = sorted(SWAPS), []
    for n, (p, i) in enumerate(pool[:len(pool) // 6]):
        l, turn = lines[p][i], n % len(kinds)
        for c in kinds[turn:] + kinds[:turn]:
            at = [k for k in range(1, len(l) - 1) if l[k] == c and l[k - 1].isalpha() and l[k + 1].isalpha()]
            if at:
                k = rng.choice(at)
                lines[p][i] = l[:k] + SWAPS[c] + l[k + 1:]
                key.append({"page": p, "number": i + 1, "at": k, "line": lines[p][i]})
                break
    return {p: "\n".join(ls) for p, ls in lines.items()}, key


def overlay_flags(program: str, images: dict[str, Path], altos: dict[str, Path], rows, folder: Path, workers: int):
    """Learn the type from the pages with most running text, then fit every page. `folder` is new and empty.
    Returns (page, line id) -> flags, and the pages that could not be fitted."""
    scans = {}
    for p, image in images.items():
        scans[p] = folder / (p + image.suffix.lower())
        scans[p].symlink_to(image.resolve())
        (folder / f"{p}.xml").symlink_to(altos[p].resolve())
    rulings = folder / "rulings.jsonl"
    with open(rulings, "w", encoding="utf-8") as fh:
        for p, placed in rows.items():
            for r in placed:
                fh.write(json.dumps({"page": p, "id": r.line.id, "text": r.text, "was": r.line.text}, ensure_ascii=False) + "\n")

    def weight(p):
        texts = [r.text for r in rows[p] if r.text]
        return sum(40 <= len(t) <= 90 and not is_table(t) for t in texts) ** 2 / max(1, len(texts))

    def run(*args):
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
        done = subprocess.run([program, *map(str, args), "--rulings", str(rulings), "--json"], capture_output=True, text=True, env=env)
        if done.returncode:
            raise RuntimeError(f"overlay-proof {args[0]} failed: {done.stderr.strip()[-400:]}")

    kind = folder / "type.npz"
    learn = [p for p in sorted(scans, key=weight) if weight(p)][-LEARN_PAGES:]
    if not learn:
        raise RuntimeError("no page has running text to learn the type from")
    run("learn", *(scans[p] for p in sorted(learn)), "--type", kind)

    def check(pages, name):
        """The folders of finished checks and the pages that failed; one bad page must not take others with it."""
        try:
            run("check", *(scans[p] for p in pages), "--type", kind, "--out", folder / name)
            return [folder / name], {}
        except RuntimeError as e:
            if len(pages) == 1:
                return [], {pages[0]: str(e)}
            done = [check([p], f"{name}-{p}") for p in pages]
            return sum((d for d, _ in done), []), {p: why for _, bad in done for p, why in bad.items()}

    parts = [part for k in range(workers) if (part := list(scans)[k::workers])]
    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(check, parts, (f"part{k}" for k in range(len(parts)))))
    failed = {p: why for _, bad in done for p, why in bad.items()}
    if len(failed) == len(scans):
        raise RuntimeError(next(iter(failed.values())))
    flags, unset = defaultdict(list), set()
    for finished in (f for d, _ in done for f in d):
        with open(finished / "flags.tsv", encoding="utf-8") as fh:
            for f in csv.DictReader(fh, delimiter="\t"):
                if f["kind"] in ("swap", "unseen"):
                    flags[f["page"], f["line"]].append(f)
                elif f["kind"] == "not set":
                    unset.add((f["page"], f["line"]))
    # a page none of whose lines were fitted is passed over without an error
    empty = {p for p, placed in rows.items() if all(not r.text or (p, r.line.id) in unset for r in placed)}
    return flags, sorted(empty | set(failed))


def check_letters(program, images, texts, altos, seconds, use_first, fraktur, workers, seed) -> tuple[list[dict], list[str], dict | None]:
    lines = {p: read_alto(a)[1] for p, a in altos.items()}
    second = {p: other_reading(lines[p], read_alto(seconds[p])[1]) for p in lines}

    def one(texts, workers):
        rows = {p: place(lines[p], texts[p]) for p in texts}
        with tempfile.TemporaryDirectory(prefix="local-checks-") as folder:
            flags, failed = overlay_flags(program, images, altos, rows, Path(folder), workers)
        return rows, letter_hits(rows, second, flags, use_first, fraktur), failed

    new, key = plant_letters(texts, random.Random(seed)) if seed is not None else ({}, [])
    together = 2 if seed is not None and workers > 1 else 1
    with ThreadPoolExecutor(together) as pool:
        planted = pool.submit(one, new, max(1, workers // together)) if new else None
        rows, hits, failed = pool.submit(one, texts, max(1, workers // together)).result()
        if planted:
            rows2, hits2, _ = planted.result()
    by_id, reports = {(p, r.line.id): r for p, placed in rows.items() for r in placed}, []
    for (p, line, i), (has, ink) in sorted(hits.items()):
        r = by_id[p, line]
        x0, y0, x1, y1 = r.line.box
        x = x0 + (x1 - x0) * (i + .5) / len(r.text)
        reports.append({"check": "letter", "page": p, "text_line": r.number, "text_has": has, "ink_fits": ink,
                        "context": r.text[max(0, i - 20):i] + "[" + has + "]" + r.text[i + 1:i + 20],
                        "box": [int(max(x0, x - 150)), y0, int(min(x1, x + 150)), y1]})
    if seed is None:
        return reports, failed, None
    placed = {(p, r.number, r.text): r.line.id for p, rs in rows2.items() for r in rs if r.text}
    caught = [(k["page"], line, k["at"]) in hits2 for k in key
              if (line := placed.get((k["page"], k["number"], unicodedata.normalize("NFC", k["line"]))))]
    return reports, failed, {"caught": sum(caught), "planted": len(caught)}


# ---------------------------------------------------------------- command line

def collect(paths: list[str]) -> dict[str, Path]:
    found = []
    for p in map(Path, paths):
        found += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES) if p.is_dir() else [p]
    out = {}
    for f in found:
        if f.stem in out:
            raise SystemExit(f"two images are called {f.stem}; give each page its own name")
        out[f.stem] = f
    if not out:
        raise SystemExit("no page images found")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="+", help="page images, or folders of them")
    ap.add_argument("--text", type=Path, required=True, help="folder of <page>.txt, as smart_ocr.py writes it")
    ap.add_argument("--out", type=Path, required=True, help="folder for report.json and the local readings")
    ap.add_argument("--models", default="dan,script/Fraktur", help="two Tesseract models that could read this print")
    ap.add_argument("--letters", action="store_true", help="also look for wrong letters (needs overlay-proof)")
    ap.add_argument("--overlay", help="the overlay-proof program, when it is not on PATH")
    ap.add_argument("--measure", action="store_true", help="plant known errors in a copy and count how many are caught")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if len(models) != 2:
        raise SystemExit("--models takes two Tesseract models, for example dan,script/Fraktur")
    if not shutil.which("tesseract"):
        raise SystemExit("the tesseract program is not installed")
    program = a.overlay or shutil.which("overlay-proof")
    if a.letters and not (program and shutil.which(program)):
        raise SystemExit("--letters needs overlay-proof: pip install git+https://github.com/johnhboyer-sys/OCR-overlay-proof "
                         "in its own environment, then --overlay <environment>/bin/overlay-proof")
    images = collect(a.pages)
    no_text = [p for p in images if not (a.text / f"{p}.txt").exists()]
    texts = {p: (a.text / f"{p}.txt").read_text(encoding="utf-8-sig").rstrip() for p in images if p not in no_text}
    no_image = sorted(f.stem for f in a.text.glob("*.txt") if f.stem not in images and not f.stem.endswith(".column-rule"))
    if not texts:
        raise SystemExit(f"no <page>.txt in {a.text} matches the images")
    a.out.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(a.workers) as pool:
        jobs = {(p, m): pool.submit(tesseract, images[p], m, a.out) for p in texts for m in models}
        altos = {m: {p: jobs[p, m].result() for p in texts} for m in models}

    fits = {m: [] for m in models}          # which model reads this print better
    for p, t in texts.items():
        for m in models:
            first, words = ocr_words(*read_alto(altos[m][p])), text_words(t)
            fits[m].append((len({i for i, j in align_words(words, first) if words[i].norm == first[j].norm}), len(words)))
    fit = {m: round(sum(x for x, _ in v) / max(1, sum(n for _, n in v)), 3) for m, v in fits.items()}
    best, other = sorted(models, key=lambda m: -fit[m])

    vocab = Counter(w.norm for t in texts.values() for w in text_words(t))

    work = [(p, t, altos[best][p], altos[other][p], vocab, 1 if a.measure else None) for p, t in texts.items()]
    if a.workers > 1 and len(work) > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            done = list(pool.map(check_words, work))
    else:
        done = [check_words(w) for w in work]
    reports = [r for d in done for r in d["reports"]]
    result = {"pages": len(texts), "models": fit, "no_text_file": no_text, "no_image": no_image,
              "not_compared": [d["page"] for d in done if not d["compared"]]}
    if a.measure:
        tally = defaultdict(lambda: {"caught": 0, "planted": 0})
        for d in done:
            for kind, ok in d["planted"]:
                tally[kind]["planted"] += 1
                tally[kind]["caught"] += ok
        result["measured"] = dict(tally)

    if a.letters:
        filled = {p: t for p, t in texts.items() if t}
        if len(filled) < MIN_LETTER_PAGES:
            result["letters_skipped"] = f"fewer than {MIN_LETTER_PAGES} pages with text: too few to learn the type"
        else:
            geometry = models[1]            # the lines the text is laid on; the other model is matched to them
            try:
                found, failed, measured = check_letters(
                    program, {p: images[p] for p in filled}, filled, {p: altos[geometry][p] for p in filled},
                    {p: altos[models[0]][p] for p in filled}, best == geometry, "frak" in best.lower(), a.workers,
                    1 if a.measure else None)
            except RuntimeError as e:           # the text reports are still good
                found, failed, measured, result["letters_skipped"] = [], [], None, str(e)
            result["letters_not_checked"] = failed
            reports += found
            if measured:
                result["measured"]["wrong letter"] = measured
    result["reports"] = reports
    (a.out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{len(texts)} pages; Tesseract agrees with the text on " + ", ".join(f"{v:.0%} of words ({m})" for m, v in fit.items()))
    for kind, m in result.get("measured", {}).items():
        print(f"planted errors caught, {kind}: {m['caught']} of {m['planted']}")
    for label, pages in (("no text file", no_text), ("text without an image", no_image),
                         ("letters could not be checked", result.get("letters_not_checked")), ("could not be compared, check by eye", result["not_compared"])):
        if pages:
            print(f"{label}: {', '.join(pages)}")
    if "letters_skipped" in result:
        print("letters not checked:", result["letters_skipped"])
    print(f"{len(reports)} places to look at -> {a.out / 'report.json'}")
    for r in reports:
        if r["check"] == "letter":
            print(f"  {r['page']} line {r['text_line']}: {r['context']} the ink fits {r['ink_fits']}")
        else:
            print(f"  {r['page']} {r['kind']} after «{r['after']}»: OCR «{r['ocr_has'][:90]}», text «{r['text_has'][:90]}»")
    return 0


if __name__ == "__main__":
    sys.exit(main())
