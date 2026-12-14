"""Local, deterministic scholarly evidence. All offsets address Unicode characters."""
import hashlib
import json
import re
from collections import Counter, defaultdict


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(record):
    return digest(json.dumps(record, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode())


def checkquote(text, quote):
    """Whitespace tolerance only, compatible with historical catalogues."""
    return bool(quote.strip()) and " ".join(quote.split()) in " ".join(text.split())


def anchor(page, text, start, end, **location):
    if not page or not 0 <= start < end <= len(text) or not text[start:end].strip():
        raise ValueError("Invalid or empty span")
    return dict(page=page, start=start, end=end, quote=text[start:end],
                sha256=digest(text.encode()), location=location)


def verify(span, text):
    """Rebinding to corrected text always requires an explicit new anchor."""
    return (0 <= span["start"] < span["end"] <= len(text)
            and span["sha256"] == digest(text.encode())
            and span["quote"] == text[span["start"]:span["end"]])


def locate(text, phrase):
    """(start, end) of the one occurrence of phrase, any run of whitespace matching any other."""
    words = phrase.split()
    if not words:
        raise ValueError("Empty phrase")
    hits = list(re.finditer(r"\s+".join(map(re.escape, words)), text))
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} occurrences of {phrase!r}")
    return hits[0].span()


def print_form(text):
    text = re.sub(r"(?<=\w)-[ \t]*\r?\n\s*(?=\w)", "", text)
    return " ".join(text.replace("\u00ad", "").translate(
        str.maketrans("’‘“”", "''\"\"")).split())


def find_segments(pages, quote):
    """Candidate pages in reading order. An ellipsis permits intervening text."""
    pieces = [print_form(s) for s in re.split(r"\[\s*(?:\.{3}|…)\s*\]|…", quote)
              if print_form(s)]
    if not pieces or min(map(len, pieces)) < 8:
        return []
    pages = [(k, print_form(v)) for k, v in pages]
    text = " ".join(v for _, v in pages)
    offset, results = 0, []
    for piece in pieces:
        pos = text.find(piece, offset)
        if pos < 0:
            return []
        offset = pos + len(piece)
        begin = 0
        for label, value in pages:
            if begin < offset and begin + len(value) > pos and label not in results:
                results.append(label)
            begin += len(value) + 1
    return results


def parallels(original, revision, size=6, variants=None):
    """Vote for target pages with unique shared word runs. Return inspectable witnesses."""
    if size < 2:
        raise ValueError("Use multiword runs")
    variants = variants or {}

    def runs(text):
        tokens = re.findall(r"\w+", print_form(text).casefold())
        tokens = [variants.get(t, t) for t in tokens]
        return {" ".join(tokens[i:i+size]) for i in range(len(tokens)-size+1)}

    def index(pages):
        result = {}
        for key, text in pages.items():
            for phrase in runs(text):
                result[phrase] = key if phrase not in result else None
        return result

    left, right = index(original), index(revision)
    hits = defaultdict(list)
    for phrase, a in left.items():
        b = right.get(phrase)
        if a is not None and b is not None:
            hits[a, b].append(phrase)
    return [dict(left=a, right=b, runs=len(matches), example=min(matches),
                 status="candidate") for (a, b), matches in sorted(hits.items())]


def page_record(source, scan, *, text=None, **metadata):
    """One row per expected scan, including failed and pending scans."""
    if not source or type(scan) is not int or scan < 1:
        raise ValueError("Expected source and one-based scan")
    key = f"{source}:{scan}"
    return dict(metadata, id=key, source=source, scan=scan,
                sha256=digest(text.encode()) if text is not None else None)


STAGES = ("captured", "transcribed", "proofread", "analysed", "cited", "blank", "pending")


def coverage(pages, stages=STAGES, group="source"):
    """Counts per stage for each group. Name the campaign's own stages and grouping field."""
    counts = defaultdict(Counter)
    seen = set()
    for p in pages:
        if p["id"] in seen:
            raise ValueError("Duplicate page " + p["id"])
        seen.add(p["id"])
        c = counts[p[group]]
        c["expected"] += 1
        for stage in stages:
            c[stage] += int(p.get(stage) is True)
        if p.get("failure"):
            c["failed"] += 1
    return {k: dict(c) for k, c in counts.items()}


def missing(pages, stage):
    """IDs that lack a stage: the retry list."""
    return sorted(p["id"] for p in pages if p.get(stage) is not True)


def validate(book):
    """Check foreign keys, dependency families, quoted spans and editorial links."""
    if book["format"] != 1:
        raise ValueError("Unknown format")

    def index(name):
        rows = book[name]
        result = {r["id"]: r for r in rows}
        if not all(result) or len(result) != len(rows):
            raise ValueError("Missing or duplicate ID in " + name)
        return result

    sources, pages, spans, claims, loci = map(index, ("sources", "pages", "anchors",
                                                     "claims", "passages"))
    units = index("units") if "units" in book else {}
    for src in sources.values():
        if not all(src.get(k) for k in ("work", "edition", "family", "access", "uri")):
            raise ValueError("Incomplete source " + src["id"])
    for p in pages.values():
        if p["source"] not in sources or p["id"] != f"{p['source']}:{p['scan']}":
            raise ValueError("Bad page " + p["id"])
    for a in spans.values():
        p = pages[a["page"]]
        if (not a["sha256"] or a["sha256"] != p["sha256"] or a["start"] < 0
                or a["end"]-a["start"] != len(a["quote"]) or not a["quote"].strip()):
            raise ValueError("Stale or malformed span " + a["id"])
    for c in claims.values():
        if not c["anchors"] or not c["passages"] or not c["text"].strip():
            raise ValueError("Unsupported claim " + c["id"])
        if c["basis"] not in ("direct", "mediated", "editorial"):
            raise ValueError("Unknown attribution")
        if c["basis"] == "mediated" and not c.get("via"):
            raise ValueError("Missing intermediary")
        if not set(c["passages"]) <= loci.keys() or not set(c["anchors"]) <= spans.keys():
            raise ValueError("Unresolved attribution")
    for link in book["relations"]:
        if (link["kind"] not in {"supports", "contests", "qualifies", "complements",
                                 "reports", "unresolved", "contradicts"}
                or link["from"] == link["to"] or not link["reason"].strip()
                or not {link["from"], link["to"]} <= claims.keys()):
            raise ValueError("Invalid relation")
    for link in book.get("alignments", []):
        a, b = link["left"], link["right"]
        kind = link["kind"]
        on = ({m for m in a+b if m in pages} | {spans[m]["page"] for m in a+b if m in spans}
              | {units[m].get("page") for m in a+b if m in units})
        if (link["passage"] not in loci or not set(a+b) <= pages.keys() | spans.keys() | units.keys()
                or not set(link.get("anchors", [])) <= spans.keys()
                or any(spans[k]["page"] not in on for k in link.get("anchors", []))
                or kind not in {"parallel", "split", "merged", "added", "removed",
                                "rewritten", "moved", "unknown"} or not (a or b)
                or (not a and kind not in ("added", "unknown"))
                or (not b and kind not in ("removed", "unknown"))
                or (kind == "added" and a) or (kind == "removed" and b)
                or (kind == "split" and len(b) < 2) or (kind == "merged" and len(a) < 2)
                or link["status"] not in ("candidate", "reviewed", "unresolved")):
            raise ValueError("Invalid alignment")
    result = {}
    for cid, c in claims.items():
        if c.get("reported_source"):
            if c["basis"] != "mediated":
                raise ValueError("Original attribution requires mediation")
            result[cid] = [sources[c["reported_source"]]["family"]]
        else:
            result[cid] = sorted({sources[pages[spans[k]["page"]]["source"]]["family"]
                                  for k in c["anchors"]})
    return result


def changes(before, after):
    """Invalidate both removed and surviving dependencies on either side of a revision.

    Uses the built-in kinds; store.changes takes a schema for kinds a project adds.
    """
    from .store import changes as diff
    return diff(before, after)


FINISHED = ("done", "closed", "complete")


def source_status(book):
    """"cited", "queued", "explained" or None for each source, in that order of precedence.

    Cited: a claim anchors on one of its pages or names it as reported_source. Queued: a task
    targets it and its state is not done, closed or complete. Explained: a disposition sentence on
    the source, or a dispositions record {id, target, reason, decided_by, decided_on} with a reason.
    """
    pages = {p["id"]: p["source"] for p in book["pages"]}
    spans = {a["id"]: pages.get(a["page"]) for a in book.get("anchors", [])}
    claims = book.get("claims", [])
    cited = {spans.get(k) for c in claims for k in c["anchors"]} | {c.get("reported_source") for c in claims}
    queued = {t.get("target") for t in book.get("tasks", []) if isinstance(t, dict)
              and str(t.get("state") or "").strip().casefold() not in FINISHED}
    explained = {d.get("target") for d in book.get("dispositions", [])
                 if str(d.get("reason") or "").strip()}
    return {s["id"]: "cited" if s["id"] in cited else "queued" if s["id"] in queued
            else "explained" if s["id"] in explained or str(s.get("disposition") or "").strip() else None
            for s in book["sources"]}


def unaccounted(book):
    """Sources that no claim cites, no open task targets and no disposition explains."""
    return sorted(k for k, v in source_status(book).items() if v is None)


def common_span(left_id, left, right_id, right, minimum=8):
    """Anchor the longest shared token run on two pages, preserving original spelling.

    Use on candidate pairs only. Punctuation and case are ignored for discovery.
    Repeated sequences and adjacent changes require editorial inspection.
    """
    from difflib import SequenceMatcher

    if minimum < 2:
        raise ValueError("Use a multiword minimum")
    tokens = [list(re.finditer(r"\w+", t)) for t in (left, right)]
    a, b = [[m.group().casefold() for m in side] for side in tokens]
    i, j, n = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    if n < minimum:
        return None
    return dict(status="candidate", words=n,
                left=anchor(left_id, left, tokens[0][i].start(), tokens[0][i+n-1].end()),
                right=anchor(right_id, right, tokens[1][j].start(), tokens[1][j+n-1].end()))
