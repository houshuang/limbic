"""Validate a local manifest or compare two evidence snapshots."""
import json
import sys
from pathlib import Path
from . import changes, coverage, validate, fingerprint, unaccounted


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
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python -m limbic.evidence BOOK.json [NEW.json]")
    books = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    results = [report(b) for b in books]
    print(json.dumps(results[0] if len(books) == 1 else changes(*books), indent=2))
    if len(books) == 1 and results[0].get("unaccounted"):
        sys.exit(1)
