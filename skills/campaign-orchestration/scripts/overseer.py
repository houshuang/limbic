#!/usr/bin/env python3
"""Run the owner's-eye overseer: a headless Claude session that looks at how the campaign is going, asks the
questions the owner would ask, acts within the authority its prompt grants, and appends a short report.

    overseer.py run --config REPO/.coordinator.json      (launchd, hourly)
    overseer.py review --config REPO/.coordinator.json   (launchd, every 2 min; starts up to review_parallel reviews)
    overseer.py status --config REPO/.coordinator.json

Config (in .coordinator.json): "overseer": {"prompt": PATH, "state": DIR, "report": PATH, "model": "opus",
"timeout_minutes": 40, "reviews": [{"request": PATH, "review": PATH}], "review_model": "fable"}. One run at a time (lock file); a run is skipped while the Claude budget refuses.
Coordinators react to events; the overseer looks at outcomes (books per hour, idle capacity, waste, quality)
because on 1 Nov 2026 the owner had to ask the same questions by hand all evening.

`review` answers a lane's REVIEW-REQUEST within minutes instead of at the next hourly run: on 2 Nov every factory fix
waited about an hour for review, and a lane that launched its own review from inside its sandbox got "Not logged in"
and nobody noticed. A failed review is reported in the overseer report and retried at most every 30 minutes.
"""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(config):
    cfg = json.loads(Path(config).read_text())
    o = cfg.get('overseer') or {}
    for key in ('prompt', 'state', 'report'):
        if not o.get(key):
            raise SystemExit(f'overseer.{key} missing in {config}')
    return cfg, o


def budget_ok():
    r = subprocess.run([sys.executable, str(HERE / 'budget.py'), 'status'], capture_output=True, text=True, timeout=60)
    line = next((l for l in r.stdout.splitlines() if l.startswith('claude:')), '')
    return line.startswith('claude: OK'), line


def coordinator_active(cfg):
    """Return a short reason if a keeper coordinator or unexpired lease is active, else None."""
    state_dir = cfg.get('state')
    if not state_dir:
        return None
    keeper = Path(state_dir) / 'keeper'
    pid_file = keeper / 'coordinator.pid'
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, 0)
            return f'coordinator pid {pid} active'
        except (OSError, ValueError):
            pass
    lease_file = keeper / 'LEASE'
    if lease_file.is_file():
        try:
            row = json.loads(lease_file.read_text())
            if float(row.get('until', 0)) > time.time():
                return f'lease held by {row.get("owner", "?")}'
        except (OSError, ValueError, TypeError):
            pass
    return None


def detect_anomalies(cfg, o):
    """Zero-token checks that justify an early overseer run inside quiet_interval_minutes."""
    anomalies = []
    now = time.time()
    repo = Path(cfg.get('repo', '.'))
    # 1. Red main-check.json
    mc = repo / 'state' / 'main-check.json'
    if mc.is_file():
        try:
            data = json.loads(mc.read_text())
            if data.get('status') == 'red':
                anomalies.append(f'main-check RED ({data.get("blocking_items", "?")} blocking items on {str(data.get("head", ""))[:9]})')
        except (OSError, ValueError):
            pass
    # 2. Unused APPROVE review older than 30 min, or unacked DRIVER-FAILED.md
    for cpath in cfg.get('campaigns', []):
        cdir = Path(cpath)
        if not cdir.is_dir():
            continue
        for lane in sorted(cdir.iterdir()):
            if not lane.is_dir() or (lane / 'RETIRED').exists():
                continue
            handled_m = (lane / 'HANDLED').stat().st_mtime if (lane / 'HANDLED').exists() else 0
            rev = lane / 'REVIEW.md'
            if rev.is_file():
                try:
                    rm = rev.stat().st_mtime
                    if rm > handled_m and now - rm > 1800 and 'APPROVE' in rev.read_text(errors='replace')[:1200]:
                        anomalies.append(f'unused REVIEW APPROVE in {lane.name} ({int((now - rm) / 60)}m old)')
                except OSError:
                    pass
            df = lane / 'DRIVER-FAILED.md'
            if df.is_file():
                try:
                    if df.stat().st_mtime > handled_m:
                        anomalies.append(f'unacked DRIVER-FAILED in {lane.name}')
                except OSError:
                    pass
    # 3. Stale actionable keeper events (>45 min old)
    state_dir = cfg.get('state')
    if state_dir:
        kstate = Path(state_dir) / 'keeper' / 'state.json'
        if kstate.is_file():
            try:
                st = json.loads(kstate.read_text())
                info = set((cfg.get('coordinator') or {}).get('info_kinds', ()))
                for ev in (st.get('events') or {}).values():
                    if ev.get('kind') not in info and now - float(ev.get('t', now)) > 2700:
                        anomalies.append(f'stale event {ev.get("kind")} {ev.get("name", "")} ({int((now - float(ev.get("t", now))) / 60)}m)')
            except (OSError, ValueError, TypeError):
                pass
    # 4. Low free disk below disk_floor_gb
    floor = cfg.get('disk_floor_gb')
    if floor:
        try:
            import shutil
            free_gb = shutil.disk_usage(str(repo if repo.exists() else '/')).free / (1024 ** 3)
            if free_gb < float(floor):
                anomalies.append(f'free disk {free_gb:.1f} GiB < floor {floor} GiB')
        except OSError:
            pass
    return anomalies


def run(config):
    cfg, o = load(config)
    state = Path(o['state']); state.mkdir(parents=True, exist_ok=True)
    lock = open(state / 'run.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('overseer: previous run still active'); return 0
    if o.get('skip_if_coordinator_live'):
        active = coordinator_active(cfg)
        if active:
            print(f'overseer: skipped ({active})'); return 0
    anomalies = []
    quiet_min = o.get('quiet_interval_minutes')
    if quiet_min:
        last_file = state / 'last.json'
        last_ok = False
        age_min = 1e9
        if last_file.is_file():
            try:
                last_data = json.loads(last_file.read_text())
                last_ok = (last_data.get('exit') == 0)
                age_min = (time.time() - float(last_data.get('t', 0))) / 60.0
            except (OSError, ValueError, TypeError):
                pass
        anomalies = detect_anomalies(cfg, o)
        if last_ok and age_min < float(quiet_min) and not anomalies:
            print(f'overseer: quiet ({age_min:.0f}m < {quiet_min}m, 0 anomalies)'); return 0
    ok, line = budget_ok()
    stamp = time.strftime('%Y%m%d-%H%M')
    if not ok:
        with open(o['report'], 'a') as f:
            f.write(f'\n## {time.strftime("%Y-%m-%d %H:%M")} · overseer skipped: {line}\n')
        return 0
    prompt = Path(o['prompt']).read_text().replace('{REPORT}', o['report']).replace('{NOW}', time.strftime('%Y-%m-%d %H:%M %Z'))
    if anomalies:
        prompt = 'Deterministic anomalies detected before this run:\n' + '\n'.join(f'- {a}' for a in anomalies) + '\n\n' + prompt
    log = state / f'run-{stamp}.log'
    env = {k: v for k, v in os.environ.items() if k not in ('ANTHROPIC_API_KEY', 'OPENAI_API_KEY')}
    cmd = ['claude', '-p', prompt, '--model', o.get('model', 'opus'), '--permission-mode', 'bypassPermissions',
           '--output-format', 'stream-json', '--verbose']
    with open(log, 'w') as out:
        try:
            p = subprocess.run(cmd, cwd=cfg.get('repo') or str(Path(config).parent), stdin=subprocess.DEVNULL,
                               stdout=out, stderr=subprocess.STDOUT, env=env, timeout=o.get('timeout_minutes', 40) * 60)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
    (state / 'last.json').write_text(json.dumps({'t': time.time(), 'exit': code, 'log': str(log)}) + '\n')
    if code != 0:
        with open(o['report'], 'a') as f:
            f.write(f'\n## {time.strftime("%Y-%m-%d %H:%M")} · overseer run failed ({code}); log {log}\n')
    return 0


REVIEW_PROMPT = """A code review was requested in {request}. It is {now}. Read the request, the previous review {review} \
if it exists, and the diff the request names. Review read-only for BLOCKING defects only: correctness bugs, data loss, \
wrong terminal states, rows that become unclaimable, double processing, bypassed holds, broken invariants, rate-limit \
and memory safety. Check that every earlier must-fix the request claims to fix is fixed with a test that fails on the \
old code. Run only the focused tests for the changed files and /usr/bin/python3 -m py_compile on changed Python files; \
never run whole-graph, native or full suites (they hold the shared disk for many minutes), and stop any single command \
after 5 minutes. Do NOT list should-fix items, nice-to-have follow-ups, style nits, cosmetics, hypothetical future \
mutation or speculative performance — non-blocking suggestions spawn unnecessary micro-lanes. Be decisive: this review \
gates production. Do not edit code or commit. If {review} exists, copy it to {backup} first. Then write {review}: a \
title naming the reviewed commit, one paragraph on what you ran, `## Verdict` with exactly APPROVE, APPROVE after N \
must-fix, or REJECT, then `## Findings` listing ONLY numbered «must fix» items with file:line and the concrete fix (or \
«None.» when APPROVE). Under 700 words."""


def review_due(item, seen, now):
    request, review = Path(item['request']), Path(item['review'])
    if not request.exists():
        return False
    mtime = request.stat().st_mtime
    if review.exists() and review.stat().st_mtime >= mtime:
        return False
    last = seen.get(str(request)) or {}
    if last.get('mtime') != mtime:
        return True
    return last.get('failures', 0) < 3 and now - last.get('t', 0) >= 1800


def review_items(o):
    """Explicit request/review pairs plus every REVIEW-REQUEST.md matched by review_globs (its REVIEW.md beside it)."""
    import glob
    items = list(o.get('reviews', []))
    known = {str(Path(i['request'])) for i in items}
    for pattern in o.get('review_globs', []):
        for request in sorted(glob.glob(pattern)):
            if request not in known:
                items.append({'request': request, 'review': str(Path(request).with_name('REVIEW.md'))})
    return items


def request_lock(state, request):
    import hashlib
    folder = state / 'review-locks'; folder.mkdir(parents=True, exist_ok=True)
    return folder / (hashlib.sha256(str(request).encode()).hexdigest()[:16] + '.lock')


def locked(path):
    with open(path, 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def launch(config, item):
    """Each review runs in its own detached process so one slow review does not hold the others."""
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'review-one', '--config', str(config),
                      item['request'], item['review']], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def review(config):
    cfg, o = load(config)
    state = Path(o['state']); state.mkdir(parents=True, exist_ok=True)
    ledger = state / 'reviews.json'
    seen = json.loads(ledger.read_text()) if ledger.exists() else {}
    items = review_items(o)
    busy = sum(1 for i in items if locked(request_lock(state, i['request'])))
    due = [i for i in items if review_due(i, seen, time.time()) and not locked(request_lock(state, i['request']))]
    if not due:
        return 0
    ok, line = budget_ok()
    if not ok:
        return 0
    for item in due[:max(0, o.get('review_parallel', 3) - busy)]:
        launch(config, item)
    return 0


def review_one(config, item):
    cfg, o = load(config)
    state = Path(o['state']); state.mkdir(parents=True, exist_ok=True)
    lock = open(request_lock(state, item['request']), 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0
    request, target = Path(item['request']), Path(item['review'])
    mtime = request.stat().st_mtime
    stamp = time.strftime('%Y%m%d-%H%M%S')
    prompt = REVIEW_PROMPT.format(request=request, review=target, now=time.strftime('%Y-%m-%d %H:%M %Z'),
                                  backup=target.with_name(f'{target.stem}-before-{stamp}.md'))
    log = state / f'review-{stamp}-{request_lock(state, request).stem}.log'
    env = {k: v for k, v in os.environ.items() if k not in ('ANTHROPIC_API_KEY', 'OPENAI_API_KEY')}
    cmd = ['claude', '-p', prompt, '--model', o.get('review_model', 'fable'), '--permission-mode', 'bypassPermissions',
           '--output-format', 'stream-json', '--verbose']
    with open(log, 'w') as out:
        try:
            code = subprocess.run(cmd, cwd=item.get('cwd') or cfg.get('repo') or str(Path(config).parent),
                                  stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env,
                                  timeout=o.get('timeout_minutes', 40) * 60).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
    written = target.exists() and target.stat().st_mtime >= mtime
    ledger = state / 'reviews.json'
    with open(state / 'reviews.lock', 'w') as ledger_lock:
        fcntl.flock(ledger_lock, fcntl.LOCK_EX)
        seen = json.loads(ledger.read_text()) if ledger.exists() else {}
        entry = seen.get(str(request)) or {}
        failures = 0 if written else (entry.get('failures', 0) + 1 if entry.get('mtime') == mtime else 1)
        seen[str(request)] = {'mtime': mtime, 't': time.time(), 'exit': code, 'log': str(log), 'failures': failures}
        ledger.write_text(json.dumps(seen, indent=1) + '\n')
    if not written:
        with open(o['report'], 'a') as f:
            f.write(f'\n## {time.strftime("%Y-%m-%d %H:%M")} · review of {request} failed ({code}, attempt {failures} of 3); '
                    f'log {log}\n')
    return 0


def status(config):
    _, o = load(config)
    last = Path(o['state']) / 'last.json'
    print(last.read_text() if last.exists() else 'no run yet')
    return 0


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['review-one'] and len(args) == 5 and args[1] == '--config':
        sys.exit(review_one(args[2], {'request': args[3], 'review': args[4]}))
    if len(args) < 3 or args[0] not in ('run', 'review', 'status') or args[1] != '--config':
        raise SystemExit(__doc__)
    sys.exit({'run': run, 'review': review, 'status': status}[args[0]](args[2]))
