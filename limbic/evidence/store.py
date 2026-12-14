"""Declared record kinds, a small state file of fingerprints and references, and change reports.

A schema names each kind's key and the fields that refer to other kinds. A book, or the records
loaded from shards, is a dict of kind -> list of rows. Kinds a schema leaves out use BUILTIN.
"""
import json
from collections import defaultdict
from pathlib import Path

from . import fingerprint

STATE = "limbic.evidence.state/1"


def _spec(spec):
    key = spec.get("key", "id")
    refs = {}
    for field, ref in (spec.get("refs") or {}).items():
        if not isinstance(ref, dict):
            ref = {"kinds": ref}
        kinds = ref.get("kinds", ref.get("kind"))
        refs[field] = {"kinds": [kinds] if isinstance(kinds, str) else list(kinds),
                       "invalidates": bool(ref.get("invalidates"))}
    out = dict(key=[key] if isinstance(key, str) else list(key), refs=refs)
    if spec.get("fields"):
        out["fields"] = spec["fields"]
    if spec.get("closed"):
        out["closed"] = True
    return out


def load_schema(source):
    """A normalised schema from a dict or a JSON file, in this form or Aurispa's schema.json.

    Aurispa's tables become closed kinds; each foreign_key becomes a reference.
    """
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf8"))
    if "tables" in source:
        kinds = {}
        for name in source.get("table_order") or list(source["tables"]):
            table = source["tables"][name]
            kinds[name] = dict(key=table["primary_key"], fields=table["fields"], closed=True,
                               refs={f: s["foreign_key"][0] for f, s in table["fields"].items()
                                     if s.get("foreign_key")})
        source = {"format": 1, "kinds": kinds}
    if source.get("format") != 1:
        raise ValueError("Unknown schema format")
    return {"format": 1, "kinds": {name: _spec(s) for name, s in source["kinds"].items()}}


BUILTIN = load_schema({"format": 1, "kinds": {
    "sources": {"key": "id"},
    "pages": {"key": "id", "refs": {"source": "sources"}},
    "anchors": {"key": "id", "refs": {"page": "pages"}},
    "passages": {"key": "id"},
    "claims": {"key": "id", "refs": {"anchors": "anchors", "passages": "passages",
                                     "reported_source": "sources"}},
    "relations": {"key": ["from", "to", "kind"], "refs": {"from": "claims", "to": "claims"}},
    "alignments": {"key": "id", "refs": {"passage": {"kind": "passages", "invalidates": True},
                                         "left": ["pages", "anchors", "units"],
                                         "right": ["pages", "anchors", "units"],
                                         "anchors": "anchors"}}}})


def _kinds(schema):
    schema = load_schema(schema) if schema is not BUILTIN else schema
    return {**BUILTIN["kinds"], **schema["kinds"]}


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def record_id(row, spec):
    """The row's key as text; a composite key joins its fields with '|'. None when a part is empty."""
    key = spec["key"]
    values = [row.get(f) for f in ([key] if isinstance(key, str) else key)]
    if any(v is None or v == "" for v in values):
        return None
    return "|".join(map(_text, values))


def _identified(rows):
    return (isinstance(rows, list) and all(isinstance(r, dict) and r.get("id") for r in rows)
            and len({_text(r["id"]) for r in rows}) == len(rows))


def _references(row, spec, index):
    """(kind, id) pairs, plus 1 for a reference that invalidates its target. A polymorphic
    reference resolves to the first listed kind holding the ID and is skipped when none does."""
    out = set()
    for field, ref in spec["refs"].items():
        value = row.get(field)
        for v in value if isinstance(value, list) else [value]:
            if v is None or isinstance(v, (dict, list)):
                continue
            v = _text(v)
            kinds = ref["kinds"]
            kind = kinds[0] if len(kinds) == 1 else next((k for k in kinds if v in index.get(k, ())), None)
            if kind:
                out.add((kind, v, 1) if ref["invalidates"] else (kind, v))
    return sorted(map(list, out))


def _rows(book, schema):
    """{kind: (spec, {id: (fingerprint, row)})} for keyed kinds, {kind: fingerprint} for the rest."""
    specs, keyed, opaque = _kinds(schema), {}, {}
    for kind, value in book.items():
        if kind == "format":
            continue
        spec = specs.get(kind) or ({"key": ["id"], "refs": {}} if _identified(value) else None)
        if spec is None or not isinstance(value, list) or not all(isinstance(r, dict) for r in value):
            opaque[kind] = fingerprint(value)
            continue
        ids = {}
        for row in value:
            fp = fingerprint(row)
            rid = record_id(row, spec) or "#" + fp[:16]
            if rid in ids and ids[rid][0] != fp:
                raise ValueError(f"Duplicate key {rid} in {kind}")
            ids[rid] = (fp, row)
        keyed[kind] = (spec, ids)
    return keyed, opaque


def state(book, schema=BUILTIN):
    """{kind: {id: [fingerprint, references]}}; a kind without keys keeps one fingerprint.

    Rows lacking a declared key get an ID from their content. Save this instead of a snapshot.
    """
    if book.get("format") == STATE:
        return book
    keyed, opaque = _rows(book, schema)
    index = {k: set(ids) for k, (_, ids) in keyed.items()}
    out = {"format": STATE, **opaque}
    for kind, (spec, ids) in keyed.items():
        out[kind] = {rid: [fp, _references(row, spec, index)] for rid, (fp, row) in ids.items()}
    return out


def changes(before, after, schema=None):
    """Changed IDs per kind and everything that depends on them, from books or state files.

    A record is dirty when a record it refers to is dirty, or, for an invalidating reference,
    the target is dirty when the referrer is. References on both sides count, so dependents of a
    removed record are found. A changed kind without keys reports ["rebuild"].
    """
    schema = schema or BUILTIN
    a, b = state(before, schema), state(after, schema)
    dirty, edges = set(), defaultdict(set)
    for kind in (a.keys() | b.keys()) - {"format"}:
        old, new = a.get(kind, {}), b.get(kind, {})
        if isinstance(old, str) or isinstance(new, str):
            if old != new:
                dirty.add((kind, "rebuild"))
            continue
        dirty |= {(kind, k) for k in old.keys() | new.keys()
                  if (old.get(k) or [None])[0] != (new.get(k) or [None])[0]}
        for side in (old, new):
            for rid, (_, refs) in side.items():
                for ref in refs:
                    if len(ref) > 2:
                        edges[kind, rid].add((ref[0], ref[1]))
                    else:
                        edges[ref[0], ref[1]].add((kind, rid))
    queue = list(dirty)
    while queue:
        for node in edges.get(queue.pop(), ()):
            if node not in dirty:
                dirty.add(node)
                queue.append(node)
    out = defaultdict(list)
    for kind, rid in sorted(dirty):
        out[kind].append(rid)
    return dict(out)
