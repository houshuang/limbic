"""Bind a complete ordered acquisition inventory to existing Smart OCR outputs."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(inventory, folder):
    seen = set()
    for scan, p in enumerate(inventory["pages"], 1):
        if p["scan"] != scan:
            raise ValueError("Supply one row per scan including gaps, in order")
        stem = p.get("stem")
        row = dict(p, source=inventory["id"], id=f"{inventory['id']}:{scan}",
                   captured=False, transcribed=False, sha256=None)
        if not stem:
            yield dict(row, failure=p.get("failure") or "missing capture")
            continue
        if stem in seen or Path(stem).name != stem or stem in (".", "..", "summary"):
            raise ValueError("Unsafe or ambiguous page stem")
        seen.add(stem)
        record = folder / (stem + ".json")
        text = folder / (stem + ".txt")
        if not record.exists():
            yield dict(row, failure="missing OCR record")
            continue
        r = json.loads(record.read_text(encoding="utf8"))
        if not re.fullmatch("[a-f0-9]{64}", p.get("image_sha256") or "") or r.get("image_sha256") != p["image_sha256"]:
            raise ValueError(f"Scan {scan} image mismatch")
        row.update(captured=True, route=r["route"], unsure_spans=r.get("unsure_spans", []),
                   confidence=r.get("confidence"), cost_usd=r.get("cost_usd"),
                   corrections=p.get("corrections", []), text_uri=text.resolve().as_uri())
        if not text.is_file() or r["route"] in ("failed", "escalation-failed"):
            row["failure"] = "missing text or failed OCR"
        else:
            row["sha256"] = sha(text)
            row["transcribed"] = bool(text.read_text(encoding="utf8").strip())
            if not row["transcribed"] and not p.get("blank"):
                row["failure"] = "check empty text"
        yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("inventory", "folder", "output"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    inv = json.loads(args.inventory.read_text(encoding="utf8"))
    if inv["expected"] != len(inv["pages"]) or not inv["id"] or not inv.get("uri"):
        ap.error("Incomplete inventory")
    if args.output.resolve().parent == args.folder.resolve() or args.output.resolve() == args.inventory.resolve():
        ap.error("Keep output separate from OCR records and input inventory")
    rows = list(export(inv, args.folder))
    result = dict(format=1, sources=[{k: v for k, v in inv.items() if k != "pages"}], pages=rows)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2).encode())
    os.replace(f.name, args.output)
    return int(any(r.get("failure") for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
