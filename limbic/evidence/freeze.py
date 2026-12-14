"""Freeze a source folder as file sizes and hashes, and list what changed since.

A changed scan text must be re-frozen deliberately; check_sources ties book sources to the freeze.
Patterns match the path relative to the root with fnmatch, where * also crosses folders.
"""
import hashlib
import os
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _match(rel, patterns):
    return any(fnmatch(rel, p) or p.startswith("**/") and fnmatch(rel, p[3:]) for p in patterns)


def _entries(root, include, exclude):
    root, out = Path(root), {}
    for folder, dirs, files in os.walk(root):
        for name in files + [d for d in dirs if os.path.islink(os.path.join(folder, d))]:
            path = Path(folder, name)
            rel = path.relative_to(root).as_posix()
            if not _match(rel, include) or _match(rel, exclude):
                continue
            entry = dict(path=rel)
            if path.is_file():
                entry.update(bytes=path.stat().st_size, sha256=_sha256(path))
            if path.is_symlink():
                entry["symlink_target"] = os.readlink(path)
            out[rel] = entry
    return out


def freeze(root, include=("**/*",), exclude=()):
    """{format, created, root, include, exclude, files: [{path, bytes, sha256, symlink_target?}], counts}.

    Symlinks are recorded with their target, and with the bytes and hash of a file they point to.
    """
    files = _entries(root, include, exclude)
    return dict(format=1, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                root=str(root), include=list(include), exclude=list(exclude),
                files=[files[k] for k in sorted(files)],
                counts={p: sum(_match(k, [p]) for k in files) for p in include})


def check(manifest, root):
    """Added, removed, changed and retargeted files under root, one message each, by path."""
    old = {f["path"]: f for f in manifest["files"]}
    new = _entries(root, manifest.get("include", ["**/*"]), manifest.get("exclude", []))
    problems = []
    for path in sorted(old.keys() | new.keys()):
        a, b = old.get(path), new.get(path)
        if a is None:
            problems.append("added " + path)
        elif b is None:
            problems.append("removed " + path)
        elif a.get("symlink_target") != b.get("symlink_target"):
            problems.append(f"retargeted {path}: {a.get('symlink_target')} -> {b.get('symlink_target')}")
        elif a.get("bytes") != b.get("bytes"):
            problems.append(f"changed {path}: {a.get('bytes')} -> {b.get('bytes')} bytes")
        elif a.get("sha256") != b.get("sha256"):
            problems.append(f"changed {path}: sha256")
    return problems


def check_sources(book, manifest):
    """Sources with a path that is not frozen, or whose parent_hash differs from the frozen hash."""
    files = {f["path"]: f for f in manifest["files"]}
    problems = []
    for source in book["sources"]:
        if not source.get("path"):
            continue
        frozen = files.get(Path(source["path"]).as_posix())
        if frozen is None:
            problems.append(f"source {source['id']}: {source['path']} is not frozen")
        elif source.get("parent_hash") != frozen.get("sha256"):
            problems.append(f"source {source['id']}: parent_hash differs from the manifest")
    return problems


def main(argv):
    """python -m limbic.evidence freeze write|check MANIFEST --root DIR"""
    import argparse, json
    ap = argparse.ArgumentParser(prog="python -m limbic.evidence freeze", description=main.__doc__)
    ap.add_argument("action", choices=("write", "check"))
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--include", action="append", help="pattern to freeze; repeat (default **/*)")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args(argv)
    if a.action == "write":
        m = freeze(a.root, tuple(a.include or ("**/*",)), tuple(a.exclude))
        a.manifest.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
        print(json.dumps(m["counts"]))
        return 0
    problems = check(json.loads(a.manifest.read_text(encoding="utf8")), a.root)
    print("\n".join(problems))
    return int(bool(problems))
