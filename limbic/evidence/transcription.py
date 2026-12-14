"""Attestations bound to the exact text and image they confirm, and reversible correction overlays.

Whether a transcription is publishable or scan-verified is derived from a valid human
attestation, never stored as a flag. Attest transcriptions, not raw OCR.
"""
from collections import defaultdict

from . import digest, fingerprint, verify

LEVELS = ("human", "model")


def attest(target, text, *, level, by, at, image_sha256=None, note=None):
    """An attestation record {id, target, text_sha256, image_sha256, level, reviewer, reviewed_at, note}."""
    if level not in LEVELS:
        raise ValueError("Level must be human or model")
    record = dict(target=target, text_sha256=digest(text.encode()), image_sha256=image_sha256,
                  level=level, reviewer=by, reviewed_at=at, note=note)
    return dict(id="att-" + fingerprint(record)[:16], **record)


def attested(att, text, image_sha256=None):
    """True while the text, and the image if the attestation names one, are unchanged."""
    return (att["text_sha256"] == digest(text.encode())
            and (att.get("image_sha256") is None or att["image_sha256"] == image_sha256))


def status(target, text, attestations, image_sha256=None):
    """"human" or "model" for the best valid attestation, "stale" if only outdated ones exist, else None."""
    mine = [a for a in attestations if a["target"] == target]
    valid = {a["level"] for a in mine if attested(a, text, image_sha256)}
    return next((level for level in LEVELS if level in valid), "stale" if mine else None)


def apply_overlay(records, corrections, *, field="text"):
    """(corrected copies, ledger). A correction is an anchor on a record ID plus a replacement.

    Stale, overlapping and unknown-record corrections are refused, and the result is refused
    unless revert_overlay reproduces the input exactly. Ledger rows add output_start, output_end
    and output_sha256. Rebind anchors on corrected records with checks.relocate.
    """
    by = defaultdict(list)
    for c in corrections:
        by[c["page"]].append(c)
    unknown = set(by) - {r["id"] for r in records}
    if unknown:
        raise ValueError("Correction for unknown record " + ", ".join(sorted(unknown)))
    output, ledger = [], []
    for record in records:
        text, parts, rows, last, shift = record[field], [], [], 0, 0
        for c in sorted(by.get(record["id"], []), key=lambda c: c["start"]):
            if not verify(c, text):
                raise ValueError("Stale correction " + c["id"])
            if c["start"] < last:
                raise ValueError("Overlapping correction " + c["id"])
            start = c["start"] + shift
            rows.append(dict(c, output_start=start, output_end=start + len(c["replacement"])))
            parts += [text[last:c["start"]], c["replacement"]]
            shift += len(c["replacement"]) - (c["end"] - c["start"])
            last = c["end"]
        new = "".join(parts) + text[last:]
        for row in rows:
            row["output_sha256"] = digest(new.encode())
        output.append(dict(record, **{field: new}))
        ledger += rows
    if revert_overlay(output, ledger, field=field) != records:
        raise ValueError("Overlay does not reverse")
    return output, ledger


def revert_overlay(output, ledger, *, field="text"):
    """The original records from corrected output and its ledger. Refuses output edited since."""
    by = defaultdict(list)
    for row in ledger:
        by[row["page"]].append(row)
    result = []
    for record in output:
        text = record[field]
        for row in sorted(by.get(record["id"], []), key=lambda r: r["output_start"], reverse=True):
            start, end = row["output_start"], row["output_end"]
            if row["output_sha256"] != digest(record[field].encode()) or text[start:end] != row["replacement"]:
                raise ValueError("Ledger does not match output " + row["id"])
            text = text[:start] + row["quote"] + text[end:]
        result.append(dict(record, **{field: text}))
    return result
