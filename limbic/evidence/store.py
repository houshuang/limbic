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


def _dangling(records, kinds):
    ids = {k: {record_id(r, kinds[k]) for r in rows} for k, rows in records.items()
           if k in kinds and isinstance(rows, list) and all(isinstance(r, dict) for r in rows)}
    errors = []
    for kind, rows in records.items():
        if kind not in ids:
            continue
        for i, row in enumerate(rows):
            for field, ref in kinds[kind]["refs"].items():
                value = row.get(field)
                for v in value if isinstance(value, list) else [value]:
                    if v is None or any(_text(v) in ids.get(k, ()) for k in ref["kinds"]):
                        continue
                    names = ref["kinds"]
                    names = ", ".join(names[:-1]) + " or " + names[-1] if len(names) > 1 else names[0]
                    errors.append(f"{_at(row, kind, i)}: {field}={v!r} does not exist in {names}")
    return errors


def check_refs(book, schema=BUILTIN):
    """References in a book that resolve to no record of a declared kind."""
    return _dangling({k: v for k, v in book.items() if k != "format"}, _kinds(schema))


class Row(dict):
    """A loaded row; .at names its shard and line for error messages."""
    at = None


def _at(row, kind, i):
    return getattr(row, "at", None) or f"{kind}:{i + 1}"


def load(directory, schema):
    """Rows per declared kind from directory/<kind>/*.jsonl, shards in name order.

    Returns (records, errors). Errors carry shard:line and cover unreadable lines and keys that
    are not strictly increasing within a shard. A kind without a folder has no rows.
    Call validate on the records next.
    """
    directory, records, errors = Path(directory), {}, []
    for kind, spec in load_schema(schema)["kinds"].items():
        rows = records[kind] = []
        for shard in sorted((directory / kind).glob("*.jsonl")):
            previous = None
            for n, line in enumerate(shard.read_text(encoding="utf8").splitlines(), 1):
                if not line.strip():
                    continue
                at = f"{kind}/{shard.name}:{n}"
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"{at}: invalid JSON: {e}")
                    continue
                if not isinstance(value, dict):
                    errors.append(f"{at}: not a JSON object")
                    continue
                row = Row(value)
                row.at = at
                rid = record_id(row, spec)
                if rid is not None and previous is not None and rid <= previous:
                    errors.append(f"{at}: key {rid!r} is not after {previous!r}")
                previous = rid if rid is not None else previous
                rows.append(row)
    return records, errors


TYPES = {"text": str, "integer": int, "real": (int, float), "boolean": bool,
         "json_array": list, "json_object": dict}


def _problem(value, field):
    if value is None:
        return None if field.get("nullable") else "may not be null"
    kind = field.get("type")
    if kind and (not isinstance(value, TYPES[kind])
                 or kind in ("integer", "real") and isinstance(value, bool)):
        return "must be " + kind
    if value == "" and not field.get("allow_empty"):
        return "may not be empty"
    if "enum" in field and value not in field["enum"]:
        return f"{value!r} is outside its vocabulary"
    return None


def validate(records, schema, rules=()):
    """Every problem in records against a schema: keys, fields, closed kinds, references.

    Each rule is a callable(records) returning more messages, for project policy.
    """
    kinds, errors = load_schema(schema)["kinds"], []
    for kind, spec in kinds.items():
        seen, fields = set(), spec.get("fields", {})
        for i, row in enumerate(records.get(kind, [])):
            at = _at(row, kind, i)
            errors += [f"{at}: missing required field {name!r}" for name, f in fields.items()
                       if f.get("required") and name not in row]
            unknown = sorted(set(row) - set(fields))
            if spec.get("closed") and unknown:
                errors.append(f"{at}: unknown field(s): {', '.join(unknown)}")
            for name, f in fields.items():
                problem = name in row and _problem(row[name], f)
                if problem:
                    errors.append(f"{at}: {name} {problem}")
            rid = record_id(row, spec)
            if rid is None:
                errors.append(f"{at}: missing key {'|'.join(spec['key'])}")
            elif rid in seen:
                errors.append(f"{at}: duplicate key {rid!r}")
            seen.add(rid)
    errors += _dangling({k: v for k, v in records.items() if k in kinds}, kinds)
    for rule in rules:
        errors += rule(records)
    return errors


def write(directory, kind, rows, schema, shard="generated"):
    """Write directory/<kind>/<shard>.jsonl sorted by key, one canonical object per line.

    The shard is replaced atomically. Rows without a key or with a repeated key are refused.
    """
    spec = _kinds(schema)[kind]
    keyed = sorted(((record_id(r, spec), r) for r in rows), key=lambda x: x[0] or "")
    keys = [k for k, _ in keyed]
    if None in keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or repeated key in " + kind)
    path = Path(directory) / kind / f"{shard}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                           for _, r in keyed), encoding="utf8")
    tmp.replace(path)
    return path


SQL_TYPES = {"text": "TEXT", "integer": "INTEGER", "real": "REAL", "boolean": "INTEGER",
             "json_array": "TEXT", "json_object": "TEXT"}


def _sql(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def build_sqlite(records, schema, path, views_sql=""):
    """A disposable SQLite read model with one table per declared kind; returns row counts.

    Columns are the declared fields, then any others found. Lists and objects are stored as JSON.
    A reference to one kind with a single-field key becomes a foreign key. Foreign-key and key
    violations are refused, and path is replaced only when the whole build succeeds.
    """
    import sqlite3
    kinds, path = load_schema(schema)["kinds"], Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        for kind, spec in kinds.items():
            rows, fields = records.get(kind, []), spec.get("fields", {})
            columns = list(dict.fromkeys([*fields, *spec["key"], *sorted({k for r in rows for k in r})]))
            defs = []
            for c in columns:
                f, ref = fields.get(c, {}), spec["refs"].get(c)
                d = f'"{c}" {SQL_TYPES.get(f.get("type"), "")}'.rstrip() + (" NOT NULL" if f.get("required") else "")
                if (ref and len(ref["kinds"]) == 1 and ref["kinds"][0] in kinds
                        and len(kinds[ref["kinds"][0]]["key"]) == 1 and f.get("type") != "json_array"
                        and not any(isinstance(r.get(c), list) for r in rows)):
                    d += f' REFERENCES "{ref["kinds"][0]}"("{kinds[ref["kinds"][0]]["key"][0]}")'
                defs.append(d)
            defs.append("PRIMARY KEY (" + ", ".join(f'"{k}"' for k in spec["key"]) + ")")
            con.execute(f'CREATE TABLE "{kind}" ({", ".join(defs)})')
            con.executemany(f'INSERT INTO "{kind}" VALUES ({", ".join("?" * len(columns))})',
                            [[_sql(r.get(c)) for c in columns] for r in rows])
        broken = con.execute("PRAGMA foreign_key_check").fetchall()
        if broken:
            raise ValueError(f"{len(broken)} foreign key violations, first in {broken[0][0]}")
        con.executescript(views_sql)
        con.commit()
    except BaseException as e:
        con.close()
        tmp.unlink(missing_ok=True)
        if isinstance(e, sqlite3.Error):
            raise ValueError(str(e)) from e
        raise
    con.close()
    tmp.replace(path)
    return {kind: len(records.get(kind, [])) for kind in kinds}
