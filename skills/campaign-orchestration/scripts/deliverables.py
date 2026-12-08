#!/usr/bin/env python3
"""Optional EXPECTS JSON: files, nonempty parseable jsonl, and a branch commit since base.

Paths are relative to the lane state directory; commit.repo is relative to it too.
Used by drive-loop and detached launch/resume, without changing lanes that have no contract.
"""
import fcntl
import os
import time
import json
import shutil
import tempfile
from pathlib import Path
import subprocess
import sys
from driver_state import driver_dirs, owns_process
from failure_report import archive, write, run

LANE_REGISTRY = Path.home() / '.agents/lanes'


def commit_repository(repo, branch):
    """A removed checkout may only resolve through its completed integration.

    A missing worktree is otherwise a refusal, never an invitation to recreate
    it or to accept a same-named branch in an arbitrary repository.
    """
    if repo.is_dir():
        return repo
    diagnostics = []
    matches = []
    for path in sorted(LANE_REGISTRY.glob('*.json')):
        try:
            row = json.loads(path.read_text())
            if not isinstance(row, dict):
                raise ValueError('expected a lane registry object')
            if not isinstance(row.get('path'), str) or not row['path']:
                raise ValueError('missing lane path')
            if Path(row['path']).resolve() != repo.resolve() or row.get('branch') != branch:
                continue
            matches.append((path, row))
        except (OSError, ValueError, TypeError) as error:
            # Unrelated historical/partial registries cannot invalidate this
            # contract. They cannot prove its release either.
            diagnostics.append(str(path) + ': ' + str(error))
    if len(matches) != 1:
        detail = '; registry diagnostics: ' + '; '.join(diagnostics) if diagnostics else ''
        raise ValueError(f'released repository {repo}: expected one matching registry for {branch}, found {len(matches)}' + detail)
    for path, row in matches:
        if not (row.get('released') and row.get('removed_utc') and row.get('integrated_commit')):
            raise ValueError(f'released repository {repo}: incomplete release in {path}')
        if not isinstance(row.get('shared_root'), str):
            raise ValueError(f'released repository {repo}: missing shared_root in {path}')
        shared = Path(row['shared_root'])
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        def ancestor(a, b):
            return subprocess.run(['git', '-C', str(shared), 'merge-base', '--is-ancestor', a, b],
                                  env=env, capture_output=True).returncode == 0
        if shared.is_dir() and ancestor(branch, row['integrated_commit']) and ancestor(row['integrated_commit'], 'HEAD'):
            return shared
        raise ValueError(f'released repository {repo}: unproved branch/integration ancestry in {path} through {shared}')


def live_driver(lane, *, children_only=False):
    for folder in driver_dirs(lane):
        if children_only and folder.resolve() == Path(lane).resolve():
            continue
        try:
            path = folder / 'driver.pid'
            pid = int(path.read_text())
            if pid <= 0 or not owns_process(folder, pid):
                continue
            os.kill(pid, 0)
            result = subprocess.run(['ps', '-o', 'lstart=', '-p', str(pid)], capture_output=True, text=True)
            started = time.mktime(time.strptime(' '.join(result.stdout.split()), '%a %b %d %H:%M:%S %Y'))
            if started <= path.stat().st_mtime + 5:
                return True
        except (OSError, ValueError):
            continue
    return False


def missing(lane):
    lane = Path(lane)
    contract = lane / 'EXPECTS'
    if not contract.exists():
        return []
    try:
        text = contract.read_text()
    except OSError as error:
        return ['invalid EXPECTS at ' + str(contract.absolute()) + ': ' + str(error)]
    try:
        spec = json.loads(text)
    except ValueError as error:
        # Coordinators write a bare list of required files; read it as {"files": [...]}.
        names = [line.strip() for line in text.splitlines() if line.strip()]
        if not names or any(' ' in n or n.startswith(('{', '[')) or '..' in n.split('/') for n in names):
            return ['invalid EXPECTS at ' + str(contract.absolute()) + ': ' + str(error)]
        spec = {'files': names}
    try:
        if not isinstance(spec, dict) or set(spec) - {'files', 'jsonl', 'commit'} or not spec:
            raise ValueError('expected files, jsonl or commit')
        errors = []
        for kind in ('files', 'jsonl'):
            paths = spec.get(kind, [])
            if not isinstance(paths, list) or any(not isinstance(p, str) or not p for p in paths):
                raise ValueError(kind + ' must be a list of paths')
            for name in paths:
                path = lane / name
                if not path.is_file():
                    errors.append('missing file: ' + name)
                elif kind == 'jsonl':
                    try:
                        count = 0
                        with path.open() as stream:
                            for line in stream:
                                if line.strip():
                                    json.loads(line); count += 1
                        if not count:
                            errors.append('empty JSONL: ' + name)
                    except (OSError, ValueError) as error:
                        errors.append('invalid JSONL: ' + name + ': ' + str(error))
        if 'commit' in spec:
            commit = spec['commit']
            repo, base, branch = lane / commit['repo'], commit['base'], commit['branch']
            repo = commit_repository(repo, branch)
            # An explicit base is required: mere branch existence is not a deliverable.
            def git(*args):
                return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True,
                                      env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')})
            ancestor = git('merge-base', '--is-ancestor', base, branch)
            count = git('rev-list', '--count', base + '..' + branch)
            if ancestor.returncode or count.returncode or not int(count.stdout.strip()):
                errors.append('missing commit: ' + branch + ' since ' + base + ' in ' + str(repo))
        return errors
    except (OSError, ValueError, TypeError, KeyError) as error:
        return ['contract evaluation failed at ' + str(contract.absolute()) + ': ' + str(error)]


def check(lane, *, allow_continuation=False):
    errors = missing(lane)
    if (errors and allow_continuation and not (Path(lane) / 'DONE.md').exists()
            and live_driver(lane, children_only=True)):
        return 0
    if errors:
        message = '# Deliverable contract failed\n\n' + '\n'.join('- ' + e for e in errors) + '\n'
        write(lane, [sys.executable, str(Path(__file__).resolve()), 'check', str(lane)], 65, reason=message)
        print(message, file=sys.stderr)
        return 65
    return 0


LIVE_LOCK = 'session.live.lock'


def copy_session_deliverables(lane):
    """Expose worktree handoffs to the campaign watcher/reviewer before checking EXPECTS."""
    lane = Path(lane)
    registry = Path(os.environ.get('LANE_REGISTRY_DIR', LANE_REGISTRY)) / (lane.name + '.json')
    if not registry.exists():
        return  # Generic campaigns need not have a worktree.
    row = json.loads(registry.read_text())
    source = Path(row['path']) / 'state'
    if not source.is_dir() or source.resolve() == lane.resolve():
        return  # A released/removed worktree has nothing left to deliver.
    for pattern in ('REVIEW-REQUEST.md', 'DONE.md', 'READY-*.md'):
        for path in sorted(source.glob(pattern)):
            if not path.is_file():
                continue
            dest = lane / path.name
            if dest.exists() and dest.stat().st_mtime_ns >= path.stat().st_mtime_ns:
                continue
            # Atomic publication keeps overseer from reading half a request;
            # copy2 preserves the source timestamp for subsequent sessions.
            fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(lane))
            os.close(fd)
            temp = Path(name)
            try:
                shutil.copy2(path, temp)
                if not dest.exists() or dest.stat().st_mtime_ns < temp.stat().st_mtime_ns:
                    temp.replace(dest)
            finally:
                if temp.exists():
                    temp.unlink()


def hold_live_session(lane):
    """(fd, None) while this process is the lane's only live session, else (None, holder pid text).

    The lock lives as long as the session wrapper: two copies of one session in one worktree (fb727, 20 Nov 12:10)
    cannot both run. The descriptor is not inherited, so a driver the session detaches never keeps it."""
    fd = os.open(str(Path(lane) / LIVE_LOCK), os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    for attempt in range(10):   # session_guard probes this lock for a moment; only a lasting holder refuses
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if attempt == 9:
                holder = os.read(fd, 64).decode(errors='replace').strip()
                os.close(fd)
                return None, holder
            time.sleep(0.2)
    os.ftruncate(fd, 0); os.write(fd, str(os.getpid()).encode())
    return fd, None


def main():
    mode, lane = sys.argv[1:3]
    if mode == 'check':
        return check(lane, allow_continuation='--allow-continuation' in sys.argv[3:])
    if mode == 'archive':
        archive(lane, ('DRIVER-FAILED.md', 'DRIVER-EXIT', 'SESSION-EXIT'))
        return 0
    if mode == 'session':
        live, holder = hold_live_session(lane)
        if live is None:
            # Leave the live session's pid and exit status alone; the caller's pid file now names us.
            print(f'refused: lane {Path(lane).name} already has a live session (pid {holder or "unknown"}, {LIVE_LOCK})', flush=True)
            if holder.isdigit():
                time.sleep(0.5)   # after the launching shell's own `echo $! > pid`
                (Path(lane) / 'pid').write_text(holder + '\n')
            return 3
    code = run(lane, sys.argv[4:], inherited=mode == 'session')
    if mode == 'session':
        try:
            copy_session_deliverables(lane)
        except (OSError, ValueError, TypeError, KeyError) as error:
            reason = 'deliverable copy failed for ' + str(lane) + ': ' + str(error)
            print(reason, file=sys.stderr)
            code = code or 65
            write(lane, sys.argv[4:], code, reason=reason)
    if code == 0 and not live_driver(lane, children_only=True):
        code = check(lane)
    (Path(lane) / 'SESSION-EXIT').write_text(str(code) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
