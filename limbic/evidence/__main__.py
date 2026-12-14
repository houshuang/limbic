"""Validate a local manifest, compare two evidence snapshots, or freeze a source folder."""
import json
import sys
from pathlib import Path
from . import changes, coverage, validate, fingerprint, unaccounted
from .store import STATE


def report(book):
    if book["format"] != 1:
        raise ValueError("Unknown format")
    totals = coverage(book["pages"])
    ids = {s["id"] for s in book["sources"]}
    if len(ids) != len(book["sources"]) or not set(totals) <= ids:
        raise ValueError("Duplicate or unknown source")
    for p in book["pages"]:
        if p["id"] != f"{p['source']}:{p['scan']}" or type(p["scan"]) is not int or p["scan"] < 1:
            raise ValueError("Invalid scan")
    for src in book["sources"]:
        if src.get("expected") is not None and any(
            p["scan"] > src["expected"] for p in book["pages"] if p["source"] == src["id"]
        ):
            raise ValueError("Out-of-range scan")
        if src.get("expected") is not None and totals.get(src["id"], {}).get("expected", 0) != src["expected"]:
            raise ValueError("Incomplete inventory " + src["id"])
    out = dict(hash=fingerprint(book), coverage=totals)
    if "claims" in book:
        out["families"] = validate(book)
        out["unaccounted"] = unaccounted(book)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        from .freeze import main
        sys.exit(main(sys.argv[2:]))
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python -m limbic.evidence BOOK.json [NEW.json]  (OLD may be a state file)\n"
                 "       python -m limbic.evidence freeze write|check MANIFEST --root DIR")
    books = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    results = [{} if b.get("format") == STATE else report(b) for b in books]
    print(json.dumps(results[0] if len(books) == 1 else changes(*books), indent=2))
    if len(books) == 1 and results[0].get("unaccounted"):
        sys.exit(1)
