#!/usr/bin/env python3
"""Keeps campaign lanes and their coordinator going without anyone watching. Spends no model tokens itself.

Run by launchd every two minutes (`tick`). Reads the repo's .coordinator.json:
    {"repo": …, "campaigns": [lane-state dirs], "state": <dir for keeper/ and handovers>,
     "handover_glob": "*HANDOVER*.md", "coordinator": {"max_starts_per_day": 16, "min_gap_minutes": 10}}

Per lane folder (one with pid or driver.pid), when its worker session is gone:
  - HANDOFF.md (or a HANDOFF.<n>.md newer than the session) and no live driver → fresh session (campaign launch.sh);
    after two short sessions in a row that leave HANDOFF.md as it was, the next fresh session waits 15 min, doubling to
    2 h (RELAUNCH-HELD, once per wait), unless HANDOFF.md changes, a STOP/PAUSED appears or the engine's use drops 5+
    points. A STOP in the lane, or in a job folder newer than the lane's last handoff, prevents any relaunch.
  - 429 / capacity in the log tail → resume the same session after a backoff, without a cap
  - ended with no DONE / READY / HANDOFF → resume it twice with msg-keeper-continue, then wake the coordinator
  - its drive-loop was killed (driver.cmd, no DRIVER-EXIT) → restart the drive-loop, no session needed
  - DRIVER-FAILED.md → resume the worker once to fix it, then wake the coordinator
While a session runs: costguard over cap → stop it and resume with msg-handoff (once per session).
Lane outcomes that need judgement (READY-*, DONE.md, a driver-only job's exit, caps, an hour's silence) become
events in <state>/keeper/EVENTS. A lane's events are cleared by `ack <lane-dir> <note>` (writes HANDLED) or RETIRED.

When events are pending and no coordinator is live, the keeper starts one (Claude by default; optional Codex) on the newest
handover. Only actionable events start one: informational kinds (INFO_KINDS, or "coordinator": {"info_kinds": [...]})
stay listed for the next coordinator but never wake one. min_gap_minutes always applies between starts, also after a
retire: a coordinator that retires within minutes gains nothing from an immediate successor (31 Oct–1 Nov: 48 starts in
2.5 h, each acknowledging a heavy-slot wait). Live means: an unexpired owner lease (`lease`; an executor or interactive
coordinator holding the integration), a `lane-keeper.py watch` heartbeat (an interactive coordinator's Monitor), a
keeper-started coordinator still running, or a registered coordinator with an assistant/tool-result entry in the last
20 minutes. `retire` (run by a coordinator after it writes its handover) checks the newest handover (at most
max_handover_chars, default 2800, in normally spaced prose; --force skips the check) and appends keeper/retired: named
sessions never count again; older signals stop counting. The headless run's log is
keeper/coordinator-<stamp>.log (stream-json); its session id is in keeper/coordinator.session and keeper.log.

    lane-keeper.py tick   [--config F] [--dry-run]
    lane-keeper.py watch  [--config F]          # Monitor command for an interactive coordinator
    lane-keeper.py retire [--config F] [--session ID] [--force]   # ID defaults to $CLAUDE_CODE_SESSION_ID
    lane-keeper.py lease  [--config F] --owner NAME --minutes N [--note TEXT] [--no-queue] | --release
    lane-keeper.py release-hold [--config F] --owners A,B --minutes N [--note TEXT] | --clear   (only these owners get the lease)
    lane-keeper.py freeze [--config F] --owner NAME --minutes N [--note TEXT] | --clear   (pause headless coordinator & queue launches while an interactive captain or freeze is active)
    lane-keeper.py ack    <lane-dir | host:lane-dir> [note…]
    lane-keeper.py status [--config F]
    lane-keeper.py pause  <lane-dir> [--config F]   # STOP + PAUSED: the drive-loop ends after its current step
    lane-keeper.py resume <lane-dir> [--config F]   # only a lane paused this way: remove STOP, restart its drive-loop

Optional config keys:
  "coordinator": {"engine": "codex"} opts into a subscription Codex successor (default "claude").
      Optional model/effort select Codex settings; existing daily/gap/stuck limits remain.
      The stream adapter captures the real thread ID and registers timestamped work events;
      per-run .session files make retire commands safe even after a successor starts.
  "remote_events": [{"ssh": "alif-ts", "path": "/srv/agents/skard/keeper/EVENTS", "prefix": "alif"}]
      each tick reads that keeper's new EVENTS lines over ssh and records them here, lane named <prefix>:<lane> and
      kept as host:<lane-dir>; they clear when the remote keeper clears them (ack host:<lane-dir> writes HANDLED there)
  "schedule": [{"at": "03:00", "kind": "CUTOFF", "note": "freeze release scope"},
               {"at": "10:00", "days": ["Tue", "Fri"], "kind": "RELEASE-DAY", "note": "start the release cycle"},
               {"at": "07:00", "date": "2026-11-01", "kind": "DEADLINE", "note": "release live"}]
      local-time events, each fired once per day it applies (days: Mon…Sun; date: one day only); they are actionable,
      so a coordinator starts for them like for READY. Fixed-time checks are what a lane event never says.
  "budget": {"enabled": true, "mirror": ["alif-ts"]}   |   {"enabled": true, "source": "holds"}
      gate starts on budget.py: the owner's reserve and pacing line per engine (Codex/Claude usage read from their
      own logs) and the autonomy window. Without autonomy no coordinator or fresh lane session starts; over the line
      nothing of that engine starts or resumes, and HOLD-<engine> files make repeating drive-loops wait. --once
      drivers (release cycles, gates) are never held. Running sessions and drivers finish their current step.
      One machine computes (it reads the account's usage) and mirrors HOLD-codex / HOLD-claude / HOLD-autonomy to the
      hosts in "mirror" over ssh; a keeper with "source": "holds" obeys those files instead of computing.
  "capacity": {"queue": "<state>/QUEUE.md", "target_lanes": 4, "every_minutes": 60}
      IDLE-CAPACITY (actionable) when fewer lanes run than target_lanes and the queue has open items («- [ ] …»),
      at most once per every_minutes: the coordinator it starts launches the next items and marks them «- [~] … → lane».
      Without it the keeper only reacts to lane events, and a plan nobody turned into lanes never starts (1 Nov).
  "disk_hooks": {"hourly": [["python3", "scripts/disk_budget.py", "report"]], "on_floor": [[…reap --execute]]}
      repo-owned disk commands, run in the repo at most hourly; on_floor only while free disk < disk_floor_gb.
  "protect_patterns": [regex]   processes the orphan reaper never touches (default: seal-to-box, sleepsafe seal-*)
  "digest": {"times": ["07:30", "19:00"]}
      keeper/STATUS.md and STATUS.html are rewritten every tick (report.py, no tokens); at these local times the
      text is mailed through notify.cmd.
  "notify": {"cmd": "/srv/agents/bin/notify", "min_gap_minutes": 30}
      new events are mailed in one batch at most once per gap
  "released_unintegrated": {"hours": 6, "lookback_days": 3, "main_ref": "main"}   (false turns it off)
      RELEASED-UNINTEGRATED (actionable, under the keeper dir) once per lane and branch head: a ~/.agents/lanes row of
      this repo in "state": "ready" (older rows: "released": true), no integration record, whose branch is not on main
      that long after release
  "detach": ["systemd-run", "--scope", "--quiet", "--collect"]
      prefix for every command the keeper starts, so lanes leave a systemd timer's cgroup instead of dying with it
Runaway checks (each tick; events are reported once per process, under the keeper dir — ack it to clear them):
  ORPHAN               a process reparented to pid 1, older than orphan_age_minutes (30), whose cwd or argv is under a
                       lane root: <repo>/.claude/worktrees, <repo>/.codex/worktrees, the campaign dirs, "worktree_roots"
  STOPPED-BUT-RUNNING  a lane with STOP whose driver.pid (or its sleepsafe) still runs 10 min after STOP
  STALE-PREVIEW        a preview server ("preview_patterns", default local.mjs / wrangler dev / http.server) in the repo,
                       older than preview_age_hours (6), with no live claude/codex/tmux/sshd/login ancestor
  RESOURCE-FLOOR       free disk < disk_floor_gb (30) or swap used > swap_ceiling_gb (20); at most once an hour until acked,
                       then only for a new reason or one a full GB worse than at the ack; clearing the limit by a full
                       GB resets it. With the
                       top 5 processes by memory and the largest dirs one level under each "disk_watch" path
  "reap_orphans": true reaps the first three (SIGTERM, SIGKILL after reap_grace_seconds, 10) and logs each pid, its
                       footprint and argv. Never reaped: the keeper's own tree, claude/codex sessions and their trees,
                       coordinator.pid, and every lane's pid / driver.pid tree (except a STOPped lane's driver).
Linux: systemd timer instead of launchd; CODEX_HOME is honoured; caffeinate is used only where it exists.
"""
from deliverables import driver_dirs, missing as missing_deliverables
from driver_state import spec as driver_spec, valid as valid_driver, owns_process

import datetime as dt
import fcntl, hashlib, json, os, re, shlex, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path
from session_guard import require_lane_workspace, last_session_id, local_codex_session, tail_text
import budget
from launch_environment import environment as launch_environment
from coordinator_card import make_card
import state_prune

DEFAULT_CONFIG = Path.home() / 'src/skard/.coordinator.json'
SCRIPTS = Path(__file__).resolve().parent
REG = Path.home() / '.agents/coordinators'
CLOSING = re.compile(r'^(DONE\.md|READY-[0-9][0-9a-z]*\.md|DRIVER-FINISHED\.json|RETIRED)$')
TRANSIENT = re.compile(r'at capacity|429 Too Many|retry limit'
                       # Claude CLI: limit results and rejected rate_limit_events; "allowed" events are routine
                       r'|usage limit|hit your (?:\w+ )?limit|rate_limit_error|overloaded_error|API Error: (?:429|529)'
                       r'|"error":\s*"rate_limit"|"rate_limit_info":\s*\{"status":\s*"rejected"', re.I)
CLAUDE_MODEL = re.compile(r'^(opus|sonnet|haiku|fable|claude-)')
FRESH_LIMIT, CONTINUE_LIMIT, QUIET = 25, 2, 3600
# A session shorter than REPEAT_SHORT that leaves HANDOFF.md unchanged repeats its predecessor; after two in a row the
# next fresh session waits REPEAT_BASE, doubling up to REPEAT_MAX (20 Nov 12:29: fb726 relaunched into its own floor).
REPEAT_SHORT, REPEAT_BASE, REPEAT_MAX = 300, 900, 7200
TRANSCRIPT_TAIL = 1_000_000  # bounded I/O even for a multi-hundred-MB session
COORD_LIVE = 1200
# Events a coordinator may read but that never justify starting one: the lane is healthy and waiting, or the keeper
# already acted (reaped). A lane silent for STALL seconds (QUIET → STALLED) is actionable.
# An open line that only states a wait is not launchable work; counting it started three coordinators on 14 Nov.
WAIT_LINE = re.compile(r'^\s*- \[ \]\s*(\*\*)?(After\b|[^.;]{0,100}?(\bwaits? on\b|\bafter the next (export|release)\b|\bafter [^.;]{1,100}\b(?:lands|completes|passes)\b|→\s*integrator))', re.I)
INFO_KINDS = {'HEAVY-WAIT', 'QUIET', 'ORPHAN', 'STOPPED-BUT-RUNNING', 'STALE-PREVIEW',
              'BUDGET-HOLD', 'BUDGET-OK', 'AUTONOMY-ENDING', 'AUTONOMY-EXPIRED', 'COORDINATOR-RATE-LIMIT',
              'CAPACITY-HELD', 'RELAUNCH-HELD'}
NOTIFY_ALWAYS = {'BUDGET-HOLD', 'AUTONOMY-ENDING', 'AUTONOMY-EXPIRED', 'COORDINATOR-RATE-LIMIT'}   # informational, but the owner must know
STALL = 3 * 3600
PROTECT_PATTERNS = [r'seal-to-box', r'sleepsafe\.py --name seal-']
HANDOVER_CHARS = 2800
RETIRE_GRACE = 60   # a retiring session still writes its last message after `retire`
_FNM = Path.home() / 'Library/Application Support/fnm/node-versions/v24.11.1/installation/bin'
PATH = ':'.join(dict.fromkeys([*([str(_FNM)] if _FNM.is_dir() else []), str(Path.home() / '.local/bin'), '/opt/homebrew/bin',
                               *os.environ.get('PATH', '').split(':'), '/usr/local/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin']))
CODEX_SESSIONS = Path(os.environ.get('CODEX_HOME', Path.home() / '.codex')) / 'sessions'
CLAUDE_PROJECTS = Path(os.environ.get('CLAUDE_CONFIG_DIR', Path.home() / '.claude')) / 'projects'
CAFFEINATE = ['caffeinate', '-i'] if shutil.which('caffeinate') else []
SSH = ['ssh', '-o', 'ConnectTimeout=10', '-o', 'BatchMode=yes']

MSG_CONTINUE = """Lane keeper (automatic): your session ended without DONE.md, READY-<n>.md or HANDOFF.md in the lane
folder. If the queue still has work, continue it now from where you were. If a long driver should carry it, start it
detached under drive-loop.sh, write HANDOFF.md (state, queue position, the command that continues it) and exit; a fresh
session will pick up when the driver finishes. If the work is finished, write READY-<n>.md or DONE.md. If it is
blocked on something outside the lane, write DONE.md naming the blocker and the file that would release it."""

MSG_DRIVER_FAILED = """Lane keeper (automatic): your driver failed; DRIVER-FAILED.md in the lane folder
names the failure (exit, contract or log tail). Fix the cause and restart the driver under drive-loop.sh, then continue the queue. If it cannot be
fixed inside the lane, write DONE.md saying what failed, what you tried, and the log path."""


def now():
    return time.time()


def stamp(t=None):
    return time.strftime('%F %T', time.localtime(t or now()))


def mtime(p):
    try:
        return Path(p).stat().st_mtime
    except OSError:
        return 0


def read_text(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return ''


def retired_ids(p):
    # Keep the existing marker format; append retirements so a later handover
    # cannot revive an older session whose registry file reappeared.
    return {line.split()[-1] for line in read_text(p).splitlines() if len(line.split()) == 3
            and line.split()[-1] != '-'}


def transcript_activity(p):
    """Last assistant/tool completion timestamp, never filesystem metadata writes.

    Read a bounded tail and discard any partial first/last JSON line. No valid
    work entry in that tail means there is no evidence this session is live.
    """
    try:
        with Path(p).open('rb') as fh:
            fh.seek(0, 2)
            start = max(0, fh.tell() - TRANSCRIPT_TAIL)
            fh.seek(start)
            if start:
                fh.readline(TRANSCRIPT_TAIL)  # incomplete first line
            lines = fh.read(TRANSCRIPT_TAIL).splitlines()
    except OSError:
        return 0
    for line in reversed(lines):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            content = (row.get('message') or {}).get('content', [])
            tool_result = row.get('type') == 'user' and isinstance(content, list) and any(
                isinstance(c, dict) and c.get('type') == 'tool_result' for c in content)
            codex_work = row.get('type') == 'item.completed' and (row.get('item') or {}).get('type') in ('agent_message', 'command_execution', 'mcp_tool_call', 'file_change', 'web_search')
            if row.get('type') != 'assistant' and not tool_result and not codex_work:
                continue
            t = dt.datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00'))
            if t.tzinfo is not None:
                return t.timestamp()
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue
    return 0


def birth(p):
    """When the file was created. Linux has no st_birthtime: for codex.log, launch.sh and resume.sh write the session
    start beside it (session-at); without either the short-session and later-handoff checks stay off."""
    p = Path(p)
    try:
        return p.stat().st_birthtime
    except AttributeError:
        pass
    except OSError:
        return 0
    try:
        return float((p.parent / 'session-at').read_text().split()[0]) if p.name == 'codex.log' and p.exists() else 0
    except (OSError, ValueError, IndexError):
        return 0


def lease_holder_pid():
    """Nearest session/job ancestor, rather than the short-lived lease CLI or its shell."""
    parent = os.getppid()
    pid, seen = parent, set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            row = subprocess.run(['ps', '-o', 'ppid=,command=', '-p', str(pid)],
                                 capture_output=True, text=True, check=True).stdout.strip()
            ppid, command = row.split(None, 1)
            # ps joins argv with spaces and no quoting, so a prompt with an apostrophe must not be shell-parsed
            names = [Path(arg).name for arg in command.split()]
            if (any(name in ('claude', 'codex', 'claude-code', 'codex.js') for name in names)
                    or 'drive-loop.sh' in names
                    or (names and names[0] in ('bash', '/bin/bash') and 'run.sh' in names)):
                return pid
            pid = int(ppid)
        except (OSError, ValueError, subprocess.CalledProcessError):
            break
    return parent


def alive(pidfile, pid=None):
    """A pid file is written after its process starts; a process that started later holds a recycled pid."""
    if Path(pidfile).name == "driver.pid" and not owns_process(Path(pidfile).parent, pid if pid is not None else read_text(pidfile)):
        return False
    try:
        pid = int(pid if pid is not None else Path(pidfile).read_text().split()[0])
        if pid <= 0:
            return False
        os.kill(pid, 0)
    except (OSError, ValueError, IndexError):
        return False
    out = subprocess.run(['ps', '-o', 'lstart=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    try:
        started = time.mktime(time.strptime(' '.join(out.split()), '%a %b %d %H:%M:%S %Y'))
    except ValueError:
        return True
    return started <= mtime(pidfile) + 5


def newest_in(d):
    try:
        return max((e.stat().st_mtime for e in os.scandir(d) if e.is_file()), default=0)
    except OSError:
        return 0


SESSION_NAMES = {'claude', 'codex'}
INTERACTIVE_NAMES = SESSION_NAMES | {'tmux', 'sshd', 'login', 'screen'}
PREVIEW_PATTERNS = [r'local\.mjs', r'wrangler\S*\s+(pages\s+)?dev', r'http\.server']


def etime_seconds(s):
    days, _, rest = s.strip().rpartition('-')
    parts = [int(p) for p in rest.split(':')]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def ps_table():
    out = subprocess.run(['ps', '-axo', 'pid=,ppid=,pgid=,etime=,rss=,command='], capture_output=True, text=True,
                         timeout=30).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6:
            pid, ppid, pgid, et, rss, cmd = parts
            rows[int(pid)] = {'pid': int(pid), 'ppid': int(ppid), 'pgid': int(pgid), 'age': etime_seconds(et),
                              'rss': int(rss), 'cmd': cmd}
    return rows


def proc_cwds(pids):
    if not pids:
        return {}
    if Path('/proc/self/cwd').exists():
        out = {}
        for p in pids:
            try: out[p] = os.readlink(f'/proc/{p}/cwd')
            except OSError: pass
        return out
    try:
        r = subprocess.run(['lsof', '-a', '-d', 'cwd', '-Fn', '-p', ','.join(map(str, pids))],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out, cur = {}, None
    for line in r.stdout.splitlines():
        if line.startswith('p'): cur = int(line[1:])
        elif line.startswith('n') and cur: out[cur] = line[1:]
    return out


def disk_free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def swap_used_gb():
    try:
        if sys.platform == 'darwin':
            m = re.search(r'used = ([\d.]+)M', subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True,
                                                               text=True, timeout=10).stdout)
            return float(m[1]) / 1024 if m else None
        info = dict(l.split(':', 1) for l in Path('/proc/meminfo').read_text().splitlines() if ':' in l)
        return (int(info['SwapTotal'].split()[0]) - int(info['SwapFree'].split()[0])) / 2**20
    except (OSError, KeyError, ValueError, subprocess.TimeoutExpired):
        return None


def top_processes(table, n=5):
    """By footprint (top's MEM on macOS, RSS elsewhere), each with its full argv from ps."""
    rows = []
    if sys.platform == 'darwin' and shutil.which('top'):
        try:
            out = subprocess.run(['top', '-l', '1', '-o', 'mem', '-n', str(n), '-stats', 'pid,mem'],
                                 capture_output=True, text=True, timeout=30).stdout.splitlines()
            start = next(i for i, l in enumerate(out) if l.split()[:1] == ['PID']) + 1
            rows = [(int(l.split()[0]), l.split()[1]) for l in out[start:start + n] if l.split()]
        except (OSError, StopIteration, ValueError, IndexError, subprocess.TimeoutExpired):
            rows = []
    if not rows:
        rows = [(p, f'{r["rss"] // 1024}M') for p, r in sorted(table.items(), key=lambda x: -x[1]['rss'])[:n]]
    return ', '.join(f'{p} {mem} {table.get(p, {}).get("cmd", "?")[:120]}' for p, mem in rows)


def largest_dirs(paths, n=5, timeout=60):
    sizes = []
    for path in paths:
        try:
            out = subprocess.run(['du', '-sk', '-d', '1', str(path)], capture_output=True, text=True, timeout=timeout).stdout
        except subprocess.TimeoutExpired:
            sizes.append((-1, f'{path} (du timed out)')); continue
        except OSError:
            continue
        for line in out.splitlines():
            kb, _, d = line.partition('\t')
            if kb.isdigit() and Path(d) != Path(path):
                sizes.append((int(kb), d))
    top = sorted(sizes, reverse=True)[:n]
    return ', '.join(f'{kb / 2**20:.1f}G {d}' if kb >= 0 else d for kb, d in top) or 'none'


def descendants(table, roots):
    children = {}
    for p, r in table.items():
        children.setdefault(r['ppid'], []).append(p)
    seen, todo = set(), [r for r in roots if r in table]
    while todo:
        p = todo.pop()
        if p in seen: continue
        seen.add(p); todo.extend(children.get(p, []))
    return seen


def ancestors(table, pid):
    out = []
    while pid in table and table[pid]['ppid'] not in (0, pid) and len(out) < 64:
        pid = table[pid]['ppid']; out.append(pid)
    return out


def session_proc(cmd, names=SESSION_NAMES):
    return any(Path(t).name in names for t in cmd.split()[:2])


class Keeper:
    def __init__(self, cfg_path, dry=False):
        self.cfg_path = Path(cfg_path).resolve()
        self.cfg = json.loads(Path(cfg_path).read_text())
        self.repo = Path(self.cfg['repo'])
        self.state_dir = Path(self.cfg.get('state', self.repo.parent / f'{self.repo.name}-state'))
        self.k = self.state_dir / 'keeper'
        self.k.mkdir(parents=True, exist_ok=True)
        self.dry = dry
        self.sf = self.k / 'state.json'
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {}
        for key in ('events', 'lanes', 'coordinator', 'remote', 'notify'):
            self.st.setdefault(key, {})
        self.gates, self.autonomous = {}, True

    # bookkeeping
    def log(self, msg):
        line = f'{stamp()} {"[dry] " if self.dry else ""}{msg}'
        print(line)
        if not self.dry:
            with open(self.k / 'keeper.log', 'a') as fh:
                fh.write(line + '\n')

    def event(self, d, kind, detail, key=None, name=None):
        if kind in ('PARKED-STALE', 'DRIVER-OWNER'):
            # Persist across acknowledgements and aliases of the same lane.
            throttle = self.st.setdefault('daily_lane_events', {})
            token = f'{Path(d).resolve()}|{kind}'
            if now() - throttle.get(token, 0) < 86400:
                return
            throttle[token] = now()
        key = key or f'{d}|{kind}'
        if key in self.st['events']:
            return
        name = name or Path(d).name
        self.st['events'][key] = {'lane': str(d), 'name': name, 'kind': kind, 'detail': detail, 't': now()}
        self.log(f'EVENT {kind} {name}: {detail}')
        line = f'{stamp()} {kind} {name} {detail} ({d})'
        if self.cfg.get('notify') and (kind in NOTIFY_ALWAYS or kind not in self.cfg.get('coordinator', {}).get('info_kinds', INFO_KINDS)):
            self.st['notify'].setdefault('queue', []).append(line)
        if not self.dry:
            with open(self.k / 'EVENTS', 'a') as fh:
                fh.write(line + '\n')

    def lane(self, d):
        return self.st['lanes'].setdefault(str(d), {})

    def save(self):
        if not self.dry:
            tmp = self.sf.with_name(f'state.json.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(self.st, indent=1))
            tmp.replace(self.sf)

    def run(self, argv, cwd, out=None):
        """Start a detached command (its own session, so it outlives the keeper)."""
        self.log('RUN ' + ' '.join(shlex.quote(a) for a in argv))
        if self.dry:
            return
        fh = open(out, 'a') if out else subprocess.DEVNULL
        process = subprocess.Popen([*self.cfg.get('detach', []), *argv], cwd=cwd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                         start_new_session=True, env={**os.environ, 'PATH': PATH, 'REPO': str(self.repo)})
        if out:
            fh.close()
        if self.cfg.get('detach'):
            time.sleep(1)   # systemd-run must leave the tick's cgroup before the tick ends

        return process

    # lanes
    @staticmethod
    def claude_lane(d):
        model = read_text(d / 'model').split()
        return bool(model and CLAUDE_MODEL.match(model[0]))

    def session_id(self, d):
        """Only an id with a session file of the lane's engine: `codex exec resume <unknown id>` silently starts a new,
        briefless session, and a Codex id cannot be resumed by claude after an engine switch."""
        sid = last_session_id(d / 'codex.log')
        if not sid:
            return None
        if Keeper.claude_lane(d):
            return sid if list(CLAUDE_PROJECTS.glob(f'*/{sid}.jsonl')) else None
        return sid if local_codex_session(sid, CODEX_SESSIONS) else None

    def acked(self, d):
        return max(mtime(d / 'HANDLED'), mtime(d / 'RETIRED'), mtime(d / 'MERGED.md'))

    def closing(self, d):
        files = [f for f in os.listdir(d) if CLOSING.match(f)]
        return max(files, key=lambda f: mtime(d / f)) if files else None

    def handoff(self, d):
        if (d / 'HANDOFF.md').exists():
            return True
        started = float(read_text(d / 'session-at') or birth(d / 'codex.log'))
        later = sorted((p for p in d.glob('HANDOFF.*.md') if mtime(p) >= started and started),
                       key=mtime, reverse=True)
        if later and not self.dry:
            (d / 'HANDOFF.md').write_text(later[0].read_text())
        return bool(later)

    def stopped(self, d):
        """The STOP that parks this lane: its own, or a job folder's written after the lane's last handoff (a worker
        that stops its own job before handing off still gets its continuation)."""
        if (d / 'STOP').exists():
            return d / 'STOP'
        last = max([mtime(p) for p in d.glob('HANDOFF*.md')] or [0])
        for job in [*driver_dirs(d)[1:], *d.glob('jobs/*')]:
            if (job / 'STOP').exists() and mtime(job / 'STOP') >= last:
                return job / 'STOP'
        return None

    def engine_used(self, engine):
        match = re.search(r'(\d+(?:\.\d+)?)% used', str(getattr(self, 'gates', {}).get(engine, (True, ''))[1]))
        return float(match[1]) if match else None

    def relaunch_held(self, d, started, lived):
        """True while a lane that keeps handing off the same text in short sessions must wait (see REPEAT_*)."""
        L = self.lane(d)
        digest = hashlib.sha256(read_text(d / 'HANDOFF.md').encode()).hexdigest()[:16]
        R = L.get('repeat')
        if not isinstance(R, dict) or R.get('handoff') != digest:
            # The session that wrote this handoff made progress; count only the sessions after it.
            R = L['repeat'] = {'handoff': digest, 'short': 0, 'seen': started}
        if started and started != R.get('seen') and (d / 'codex.log').exists():
            R.update(seen=started, ended=mtime(d / 'codex.log'), short=R.get('short', 0) + 1 if lived < REPEAT_SHORT else 0)
        if R.get('short', 0) < 2:
            return False
        engine = self.lane_engine(d)
        used = self.engine_used(engine)
        if R.get('used') is None:
            R['used'] = used
        elif used is not None and used <= R['used'] - 5:   # the engine's window reset: a budget floor may have lifted
            L.pop('repeat', None)
            return False
        until = R.get('ended', 0) + min(REPEAT_MAX, REPEAT_BASE * 2 ** (R['short'] - 2))
        if now() >= until:
            return False   # one more try; another short repeat doubles the wait
        if R.get('reported') != R['short']:
            R['reported'] = R['short']
            self.event(d, 'RELAUNCH-HELD', f'{R["short"]} short sessions in a row left HANDOFF.md unchanged; next fresh '
                       f'session after {stamp(until)} unless HANDOFF.md changes, a STOP/PAUSED is written and removed, or '
                       f'{engine} use drops', key=f'{d}|RELAUNCH-HELD|{digest}|{R["short"]}')
        return True

    def launch(self, C, d, why):
        # A live owned child driver is already the lane's continuation.
        if any(alive(p / 'driver.pid') for p in driver_dirs(d)):
            return
        stop = self.stopped(d)
        if stop:
            L = self.lane(d)
            if L.get('stop_logged') != f'{stop}|{int(mtime(stop))}':
                L['stop_logged'] = f'{stop}|{int(mtime(stop))}'
                self.event(d, 'RELAUNCH-HELD', f'{stop} (newer than the last handoff) prevents a fresh session; remove it '
                           'to continue the lane', key=f'{d}|RELAUNCH-HELD|{stop}|{int(mtime(stop))}')
            return 'held'
        try:
            require_lane_workspace(d)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return self.event(d, 'LANE-WORKSPACE', str(error))
        n = int((d / 'fresh').read_text()) if (d / 'fresh').exists() else 0
        if n >= FRESH_LIMIT:
            return self.event(d, 'FRESH-LIMIT', f'{n} fresh sessions')
        started = float(read_text(d / 'session-at') or birth(d / 'codex.log'))
        lived = mtime(d / 'codex.log') - started
        if self.relaunch_held(d, started, lived):
            return 'held'
        made_driver = any(alive(p / 'driver.pid') or mtime(p / 'driver.pid') >= started for p in [*driver_dirs(d), *d.glob('jobs/*')])
        fresh_at = float((d / 'fresh-at').read_text() or 0) if (d / 'fresh-at').exists() else 0
        if (d / 'codex.log').exists() and lived < 300 and not made_driver and fresh_at and started >= fresh_at:
            return self.event(d, 'SHORT-SESSION', f'last fresh session lived {lived:.0f}s and started no driver')
        model = (d / 'model').read_text().split() if (d / 'model').exists() else []
        if not self.may_spend(self.lane_engine(d), d, new=True):
            return
        # The shell checks again under the session lock; this first check must
        # precede the keeper's fresh-launch accounting as well.
        try:
            launch_environment(d, 'claude' if Keeper.claude_lane(d) else 'codex', path=PATH)
        except (OSError, ValueError) as error:
            return self.event(d, 'LAUNCH-REFUSED', str(error))
        if not self.dry:
            (d / 'fresh').write_text(str(n + 1)); (d / 'fresh-at').write_text(str(int(now())))
        self.log(f'FRESH {d.name} ({why})')
        # Campaigns may carry a copied pre-guard launcher. Use the versioned
        # entrypoint so manual resumes and keeper launches share admission.
        self.run(['env', f'CAMPAIGN_DIR={C}', 'bash', str(SCRIPTS / 'launch.sh'), d.name, *model], self.repo, C / 'autoresume.log')
        return True

    def resume(self, C, d, msg_file, why):
        if (d / 'STOP').exists():   # a parked lane is never resumed (its job folders' STOPs only stop fresh sessions)
            return
        try:
            require_lane_workspace(d)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return self.event(d, 'LANE-WORKSPACE', str(error))
        if not self.session_id(d):
            if Keeper.claude_lane(d):   # engine switched to Claude (or its session never started): brief + HANDOFF
                return self.launch(C, d, f'{why}; no Claude session to resume')
            return self.event(d, 'ENDED', f'{why}; no session id in codex.log to resume')
        if not self.may_spend(self.lane_engine(d), d):
            return
        self.log(f'RESUME {d.name} ({why})')
        self.run(['bash', str(SCRIPTS / 'resume.sh'), str(C), d.name, str(msg_file)], self.repo, C / 'autoresume.log')

    def msg(self, name, text):
        p = self.k / name
        if not p.exists() or p.read_text() != text:
            p.write_text(text)
        return p

    def costguard(self, C, lanes):
        g = C / 'costguard.py'
        if not lanes or not g.exists():
            return
        r = subprocess.run([sys.executable, str(g), *lanes], capture_output=True, text=True, timeout=120)
        for name in r.stdout.split():
            d = C / name
            pid = (d / 'pid').read_text().strip()
            if (d / 'forced-handoff').exists() and (d / 'forced-handoff').read_text().strip() == pid:
                continue
            self.log(f'COST-CAP {name}: stopping session {pid} for a handoff')
            if self.dry:
                continue
            for target in subprocess.run(['pgrep', '-P', pid], capture_output=True, text=True).stdout.split() + [pid]:
                try:
                    os.kill(int(target), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(3)
            if self.start_next_command(d):
                (d / 'forced-handoff').write_text(pid)
                continue
            if not self.session_id(d):
                self.event(d, 'ENDED', 'cost handoff refused: no valid local session to resume')
                (d / 'forced-handoff').write_text(pid)
                continue
            self.run(['bash', str(SCRIPTS / 'resume.sh'), str(C), name, str(C / 'msg-handoff.md')], self.repo, C / 'autoresume.log')
            time.sleep(1)
            (d / 'forced-handoff').write_text((d / 'pid').read_text().strip())

    def start_next_command(self, d):
        """NEXT-COMMAND is one approved drive-loop argv, consumed after a detached start."""
        path = d / 'NEXT-COMMAND'
        if not path.exists(): return False
        if any(alive(p / 'driver.pid') for p in driver_dirs(d)): return True
        if (d / 'STOP').exists(): return False
        try:
            lines = path.read_text().strip().splitlines()
            if len(lines) != 1: raise ValueError('expected one command line')
            argv = shlex.split(lines[0])
            if argv and argv[0] in ('bash', '/bin/bash'): argv = argv[1:]
            if not argv or Path(argv[0]).resolve() != (SCRIPTS / 'drive-loop.sh').resolve():
                raise ValueError('expected the installed drive-loop.sh')
            args = argv[1:]
            if args and args[0] == '--once': args = args[1:]
            if len(args) < 5 or Path(args[0]).resolve() != d.resolve() or args[3] != '--' or int(args[2]) <= 0:
                raise ValueError('expected this lane, name, positive limit, --, driver argv')
        except (ValueError, OSError) as error:
            self.log(f'NEXT-COMMAND {d.name}: refused ({error})')
            return False
        if argv[1:2] != ['--once'] and not self.may_spend(self.lane_engine(d), d):
            return True
        process = self.run(['bash', *argv], self.repo, d / 'driver.log')
        if not self.dry:
            if not alive(d / 'driver.pid'):
                (d / 'driver.pid').write_text(str(process.pid) + '\n')
            path.unlink()
        return True

    INTEGRATED_KEYS = ('integrated_commit', 'integrated_utc', 'integration_receipt', 'bundle_commit', 'removed_utc')
    CLOSED_STATUS = re.compile(r'removed|merged|reconciled|historical|archived|superseded|abandoned|closed|complete', re.I)

    LANE_STATES = ('working', 'ready', 'held', 'landed', 'archived')

    def lane_released(self, row):
        """A lifecycle "state" wins; rows without one carry the older "released" flag."""
        state = row.get('state')
        if isinstance(state, str) and state in self.LANE_STATES:
            return state == 'ready'
        return row.get('released') is True and not row.get('hold')

    def released_unintegrated(self):
        """RELEASED-UNINTEGRATED once per lane and head: a released registry row of this repo, with no integration
        record, whose branch head is not on main `hours` (6) after release. 18–19 Nov: for1739-fornbref waited a night
        unnoticed. Rows older than lookback_days (3) are history; each row's git check runs at most hourly."""
        cfg = self.cfg.get('released_unintegrated', {})
        if cfg is False or not isinstance(cfg, dict) or cfg.get('enabled') is False:
            return
        hours, lookback = float(cfg.get('hours', 6)), float(cfg.get('lookback_days', 3)) * 86400
        main = cfg.get('main_ref', 'main')
        registry = Path(os.environ.get('LANE_REGISTRY_DIR', Path.home() / '.agents/lanes'))
        repo = self.repo.resolve()
        checked = self.st.setdefault('released_checked', {})
        reported = self.st.setdefault('released_reported', {})
        t, current = now(), set()
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}

        def git(*args):
            return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, timeout=30, env=env)

        for f in registry.glob('*.json'):
            m = mtime(f); age = t - m
            if age < hours * 3600 or age > lookback:
                continue
            key = str(f); current.add(key)
            seen = checked.get(key)
            if isinstance(seen, dict) and seen.get('m') == int(m) and t - seen.get('t', 0) < 3600:
                continue
            checked[key] = {'m': int(m), 't': t}
            try:
                row = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if (not isinstance(row, dict) or not self.lane_released(row) or any(row.get(k) for k in self.INTEGRATED_KEYS)
                    or self.CLOSED_STATUS.search(str(row.get('status') or ''))):
                continue
            root, path, branch = row.get('shared_root'), row.get('path'), row.get('branch')
            try:
                mine = Path(root).resolve() == repo if isinstance(root, str) and root else (
                    isinstance(path, str) and repo in Path(path).resolve().parents)
            except (OSError, ValueError):
                mine = False
            if not mine or not isinstance(branch, str) or not branch:
                continue
            head = git('rev-parse', '-q', '--verify', f'refs/heads/{branch}^{{commit}}').stdout.strip()
            if not head or git('merge-base', '--is-ancestor', head, main).returncode != 1:
                continue   # gone, on main, or git could not tell
            name = str(row.get('lane') or f.stem)
            if reported.get(name) == head:
                continue
            reported[name] = head
            self.event(self.k, 'RELEASED-UNINTEGRATED', f'{name}: released {age / 3600:.0f} h ago (registry mtime), branch '
                       f'{branch} at {head[:9]} is not on {main} and the registry records no integration ({f})',
                       key=f'released|{name}|{head}', name=name)
        for key in [k for k in checked if k not in current]:
            del checked[key]

    def check_release_scope(self):
        """A scope contains commits or paths to READY files containing commit IDs."""
        configured = self.cfg.get('release_scope')
        if not configured: return
        path = Path(configured)
        if not path.is_absolute(): path = self.repo / path
        try: raw = path.read_bytes()
        except OSError as error:
            self.log(f'RELEASE-SCOPE: {error}'); return
        digest = hashlib.sha256(raw).hexdigest()
        if digest in self.st.get('release_ready', []): return
        hold = read_text(self.state_dir / 'RELEASE-CYCLE-RUNNING')
        pid = re.search(r'^pid=(\d+)$', hold, re.M)
        if pid and alive(self.state_dir / 'RELEASE-CYCLE-RUNNING', pid=int(pid[1])): return
        items = []
        for line in raw.decode().splitlines():
            item = line.split('#', 1)[0].strip()
            if not item: continue
            if re.fullmatch(r'[0-9a-f]{7,40}', item):
                items.append(item); continue
            ready = path.parent / item
            if not ready.suffix: ready = ready.with_suffix('.md')
            text = read_text(ready)
            # Bases, incident commits and numeric measurements are not heads.
            commits = re.findall(r'\b(?:HEAD|commit)\s*[:=]?\s*`?([0-9a-f]{7,40})\b', text, re.I)
            if not commits: return
            items.extend(commits)
        if not items: return
        for commit in items:
            result = subprocess.run(['git', '-C', str(self.repo), 'merge-base', '--is-ancestor', commit, 'main'],
                                    capture_output=True)
            if result.returncode: return
        self.event(path, 'RELEASE-READY', f'all {len(items)} scope commits are on main; no release cycle running',
                   key=f'release|{digest}')
        self.st.setdefault('release_ready', []).append(digest)

    def waiting_heavy(self, d):
        for path in [d / 'codex.log', *(p / 'driver.log' for p in driver_dirs(d))]:
            lines = tail_text(path).splitlines()
            if lines and re.search(r'heavy\.sh:.*(?:waiting|lock|slots?)', lines[-1]): return True
        # Slot-count waits can be silent. A heavy wrapper sleeping under this
        # lane is queued; a wrapper with the actual job child is running work.
        result = subprocess.run(['ps', '-axo', 'pid=,ppid=,command='], capture_output=True, text=True)
        rows = []
        for line in result.stdout.splitlines():
            fields = line.split(None, 2)
            if len(fields)==3 and fields[0].isdigit() and fields[1].isdigit():
                rows.append((int(fields[0]), int(fields[1]), fields[2]))
        tracked = [d / 'pid', *(p / 'driver.pid' for p in driver_dirs(d))]
        descendants = {int(read_text(p)) for p in tracked if read_text(p).isdigit()}
        while True:
            found = {pid for pid, parent, _ in rows if parent in descendants}
            if found <= descendants: break
            descendants.update(found)
        wrappers = {pid for pid, _, command in rows if pid in descendants and
                    re.search(r'(?:^|\s)(?:\S*/)?heavy\.sh(?:\s|$)', command)}
        return any(parent in wrappers and re.match(r'(?:\S*/)?sleep(?:\s|$)', command)
                   for _, parent, command in rows)

    def tend_driver(self, C, d, driver):
        L = self.lane(driver)
        cmd = driver / 'driver.cmd'
        if cmd.exists() and not valid_driver(driver):
            self.event(d, 'DRIVER-OWNER', 'refused invalid/aliased driver ownership: ' + str(cmd))
            return True
        exit_note = (driver / 'DRIVER-EXIT').read_text().strip() if (driver / 'DRIVER-EXIT').exists() else None
        if ((driver / 'driver.pid').exists() and cmd.exists() and exit_note in (None, 'term') and not (driver / 'DRIVER-FAILED.md').exists()
                and not (driver / 'STOP').exists()):   # a stopped job stays stopped, however its drive-loop ended
            spec = driver_spec(driver)
            name = [a for a in spec['args'] if a != '--once'][1]
            if subprocess.run(['pgrep', '-f', f'sleepsafe.py --name {name} '], capture_output=True).returncode == 0:
                self.event(d, 'DRIVER-ORPHAN', f'drive-loop is gone but its driver {name} still runs', key=f'{driver}|ORPHAN|{int(mtime(driver / "driver.pid"))}'); return True
            L['restarts'] = [t for t in L.get('restarts', []) if now() - t < 6 * 3600]
            if len(L['restarts']) >= 3:
                self.event(d, 'DRIVER-DYING', 'drive-loop killed three times in six hours', key=f'{driver}|DYING|{int(L["restarts"][0])}'); return True
            if '--once' not in spec['args'] and not self.may_spend(self.lane_engine(d), d):
                return True
            L['restarts'].append(now())
            self.log(f'DRIVER-RESTART {d.name}: drive-loop was killed ({exit_note or "no exit recorded"})')
            self.run(['bash', str(SCRIPTS / 'drive-loop.sh'), *spec['args']], spec['cwd'], driver / 'driver.log'); return True
        failed = driver / 'DRIVER-FAILED.md'
        if failed.exists() and mtime(failed) > self.acked(d):
            self.event(d, 'DRIVER-FAILED', read_text(failed)[:1200], key=f'{driver}|DF|{int(mtime(failed))}')
            if (d / 'pid').exists() and L.get('driver_failed') != int(mtime(failed)):
                L['driver_failed'] = int(mtime(failed))
                self.resume(C, d, self.msg(f'msg-driver-failed-{d.name}.md', MSG_DRIVER_FAILED + '\nFailure report: ' + str(failed)), 'driver failed'); return True
            return True
        return False

    def parked_stale(self, d, running):
        if running or (d / 'RETIRED').exists():
            return False
        stop = d / 'STOP'
        handoffs = list(d.glob('HANDOFF*.md'))
        handoff = max(handoffs, key=mtime) if handoffs else None
        anchor = stop if stop.exists() else handoff
        if anchor is None or now() - mtime(anchor) < 86400:
            return False
        L = self.lane(d)
        if now() - L.get('parked_stale_at', 0) >= 86400:
            L['parked_stale_at'] = now()
            self.event(d, 'PARKED-STALE', f'{anchor.name} idle over 24h; review wait condition and existing workspace, continue or RETIRE',
                       key=f'{d}|PARKED-STALE|{int(now() // 86400)}')
        return True  # stale handoffs require a coordinator decision, never an automatic duplicate launch

    def final_close(self, d):
        close = self.closing(d)
        if close and close.startswith('READY-') and self.handoff(d) and mtime(d / 'HANDOFF.md') > mtime(d / close):
            return None   # checkpoint already reported; a handoff written after it says the queue goes on
        return close

    def restarts_itself(self, d):
        """True when tend() would relaunch or resume this lane's session rather than wait for a coordinator."""
        if (d / 'STOP').exists() or not (d / 'pid').exists() or self.final_close(d):
            return False
        handoffs = list(d.glob('HANDOFF*.md'))
        return not handoffs or now() - max(map(mtime, handoffs)) < 86400

    def tend(self, C, d):
        L = self.lane(d)
        if (d / 'STOP').exists() or (d / 'PAUSED').exists():
            L.pop('repeat', None)   # an owner's park and release restarts the short-session count
        drivers = driver_dirs(d)
        s_alive, d_alive = alive(d / 'pid'), any(alive(p / 'driver.pid') for p in drivers)
        # Retirement is an explicit disposition of this execution, including
        # failed historical contracts and a subsequently removed cwd. Never
        # reinterpret it as acceptance, or let an old retirement hide new work.
        retired = mtime(d / 'RETIRED')
        activity = [d / 'pid', d / 'session-at', d / 'NEXT-COMMAND', *d.glob('HANDOFF*.md')]
        children = [p for p in d.iterdir() if p.is_dir() and not p.is_symlink()
                    and ((p / 'driver.cmd').exists() or (p / 'driver.pid').exists())]
        for folder in [d, *children]:
            activity.extend(folder / name for name in ('driver.cmd', 'driver.pid', 'DRIVER-EXIT', 'DRIVER-FAILED.md'))
        if retired and read_text(d / 'RETIRED') and not s_alive and not d_alive and all(mtime(p) <= retired for p in activity):
            return
        progress = max(newest_in(p) for p in drivers)
        quiet = now() - progress
        # A review that lands after the lane's worker exited has nobody to act on it (12 Nov: two must-fix reviews sat
        # 25 and 40 min). Wake the coordinator, unless this tick restarts the worker, which then reads it itself.
        # Checked before parked_stale, which returns early for lanes stopped over a day ago.
        review = mtime(d / 'REVIEW.md')
        if (not s_alive and not d_alive and review > self.acked(d) and now() - review < 86400
                and not self.restarts_itself(d)):
            self.event(d, 'REVIEW', f'REVIEW.md written {stamp(review)} with no live session or driver: apply its '
                       'must-fixes or integrate, then write HANDLED', key=f'{d}|REVIEW|{int(review)}')
        if self.parked_stale(d, s_alive or d_alive):
            return
        if not s_alive and not d_alive and not (d / 'STOP').exists():
            for driver in drivers:
                if (driver / 'DRIVER-FAILED.md').exists() and self.tend_driver(C, d, driver):
                    return
            completed = (read_text(d / 'SESSION-EXIT') == '0' or
                         any(read_text(p / 'DRIVER-EXIT') == '0' for p in drivers) or self.closing(d))
            interrupted = any((p / 'driver.cmd').exists() and read_text(p / 'DRIVER-EXIT') in ('', 'term') for p in drivers)
            if completed and not interrupted:
                errors = missing_deliverables(d)
                if errors:
                    self.event(d, 'DRIVER-FAILED', '; '.join(errors))
                    return
        # A READY-<n> is a checkpoint for the integrator, not the end of the lane: report it even while work goes on.
        for f in os.listdir(d):
            if f.startswith('READY-') and CLOSING.match(f) and mtime(d / f) > self.acked(d):
                self.event(d, 'READY', f'{f} written {stamp(mtime(d / f))}', key=f'{d}|{f}|{int(mtime(d / f))}')
        if s_alive or d_alive:
            # With no session to notice, a live watcher or waiter must not hide a sibling job that already failed.
            for driver in (drivers if not s_alive else []):
                failed = driver / 'DRIVER-FAILED.md'
                if failed.exists() and not alive(driver / 'driver.pid') and mtime(failed) > self.acked(d):
                    self.event(d, 'DRIVER-FAILED', read_text(failed)[:1200], key=f'{driver}|DF|{int(mtime(failed))}')
            if self.waiting_heavy(d):
                # An ack clears pending events. Do not recreate this healthy
                # wait on every tick until the lane starts a new driver/session.
                started = max(mtime(d / 'pid'), *(mtime(p / 'driver.pid') for p in drivers))
                if started > self.acked(d):
                    self.event(d, 'HEAVY-WAIT', 'waiting on the heavy lock; lane remains running',
                               key=f'{d}|HEAVY-WAIT|{int(started)}')
                return
            if quiet > STALL:
                self.event(d, 'STALLED', f'{"session" if s_alive else "driver"} running, lane folder silent {quiet/3600:.1f} h',
                           key=f'{d}|STALLED|{int(progress)}')
            elif quiet > QUIET:
                bucket = int(progress)
                self.event(d, 'QUIET', f'{"session" if s_alive else "driver"} running, lane folder silent {quiet/60:.0f} min',
                           key=f'{d}|QUIET|{bucket}')
            return
        close = self.final_close(d)
        if close:
            if mtime(d / close) > self.acked(d):
                self.event(d, close.split('.')[0].split('-')[0], f'{close} written {stamp(mtime(d / close))}',
                           key=f'{d}|{close}|{int(mtime(d / close))}')
            return
        if (d / 'STOP').exists():
            return
        if self.start_next_command(d): return
        for driver in drivers:
            if self.tend_driver(C, d, driver): return
        if not (d / 'pid').exists():
            for driver in drivers:
                ex = driver / 'DRIVER-EXIT'
                if ex.exists() and mtime(ex) > self.acked(d):
                    code = ex.read_text().strip()
                    self.event(d, 'JOB-FINISHED' if code == '0' else 'JOB-FAILED', f'{driver.name}: drive-loop exit {code}', key=f'{driver}|EXIT|{int(mtime(ex))}')
            return
        if self.handoff(d):
            # A drive-loop under jobs/ that is still writing is the lane's continuation; one silent past STALL is reported.
            if any(alive(p) and now() - newest_in(p.parent) < STALL for p in d.glob('jobs/*/driver.pid')):
                return
            # A launched continuation needs no coordinator; a failed one surfaces as SHORT-SESSION or FRESH-LIMIT.
            if self.launch(C, d, 'handoff, no live driver') not in (True, 'held'):
                self.event(d, 'HANDOFF-IDLE', 'HANDOFF.md without a live driver; continuation still required')
            return
        tail = tail_text(d / 'codex.log')
        if TRANSIENT.search(tail):
            streak = L.get('transient', 0)
            wait = 60 if streak < 3 else 300
            if now() - mtime(d / 'codex.log') < wait:
                return
            L['transient'] = streak + 1
            return self.resume(C, d, C / 'msg-capacity.md', f'429/capacity #{streak + 1}')
        L['transient'] = 0
        sid = self.session_id(d)
        if L.get('continue_sid') != sid:
            L['continue_sid'], L['continues'] = sid, 0
        if L.get('continues', 0) < CONTINUE_LIMIT:
            L['continues'] = L.get('continues', 0) + 1
            L['continued_at'] = now()
            return self.resume(C, d, self.msg('msg-keeper-continue.md', MSG_CONTINUE), f'ended without DONE/READY/HANDOFF, continue #{L["continues"]}')
        self.event(d, 'ENDED', f'session ended {CONTINUE_LIMIT + 1} times without DONE/READY/HANDOFF', key=f'{d}|ENDED|{sid}')

    def lanes(self):
        for c in self.cfg.get('campaigns', []):
            C = Path(c)
            if not C.is_dir():
                continue
            yield C, [d for d in sorted(C.iterdir()) if d.is_dir() and ((d / 'pid').exists() or (d / 'STOP').exists() or any(d.glob('HANDOFF*.md')) or any((p / 'driver.pid').exists() for p in driver_dirs(d)))]

    def clear_events(self, remote_pending):
        cleared = set()
        for key, e in list(self.st['events'].items()):
            if key.startswith('remote|'):
                host = e['lane'].split(':', 1)[0]
                # A host dropped from remote_events (e.g. a renamed ssh alias) is never polled again,
                # so its events would stay pending forever and keep starting coordinators.
                configured = {r['ssh'] for r in self.cfg.get('remote_events', [])}
                if host not in configured or (host in remote_pending and (e['lane'], e['kind']) not in remote_pending[host]):
                    del self.st['events'][key]
                    cleared.add(key)
                continue
            d = Path(e['lane'])
            if not d.exists() or self.acked(d) > e['t']:
                del self.st['events'][key]
                cleared.add(key)
        S = self.st.get('coordinator') or {}
        if cleared and any(k in cleared for k in S.get('last_keys', [])):
            S['same'] = 0
            S['stuck_noted'] = False

    # another machine's keeper
    def pull_remote(self):
        """New lines of each remote keeper's EVENTS become events here. Returns {host: {(host:lane, kind)}} of what the
        remote keeper still has pending, for hosts that answered; an unreachable host keeps its events as they are."""
        pending = {}
        for r in self.cfg.get('remote_events', []):
            host, path = r['ssh'], r['path']
            prefix = r.get('prefix', host.split('-')[0])
            R = self.st['remote'].setdefault(f'{host}:{path}', {'offset': 0})
            q = shlex.quote(path)
            state = shlex.quote(str(Path(path).parent / 'state.json'))
            beat = shlex.quote(str(Path(path).parent / 'heartbeat'))
            cmd = (f'f={q}; s=$(wc -c < "$f" 2>/dev/null || echo 0); echo "$s $(( $(date +%s) - $(stat -c %Y {beat} 2>/dev/null || echo 0) ))"; '
                   f'o={R["offset"]}; [ "$s" -lt "$o" ] && o=0; echo "$o"; tail -c +$((o + 1)) "$f" 2>/dev/null | head -c $((s - o)); '
                   f'echo; echo "--state--"; cat {state} 2>/dev/null')
            try:
                out = subprocess.run([*SSH, host, cmd], capture_output=True, text=True, timeout=40)
                if out.returncode != 0:
                    raise OSError(f'ssh exit {out.returncode}: {out.stderr.strip()[:200]}')
                head, rest = out.stdout.split('\n', 1)
                _, age = (int(x) for x in head.split())
                start, rest = rest.split('\n', 1)
                start_off = int(start)
                body, _, state_txt = rest.rpartition('\n--state--\n')
            except (OSError, ValueError, subprocess.TimeoutExpired) as e:
                if not R.get('failing'):
                    R['failing'] = True
                    self.log(f'REMOTE {host}: cannot read {path} ({e}); keeping its events, will retry each tick')
                continue
            if R.pop('failing', None):
                self.log(f'REMOTE {host}: reachable again')
            complete = body[:body.rfind('\n') + 1]   # a line still being written waits for the next tick
            for line in complete.splitlines():
                m = re.match(r'^(\S+ \S+) (\S+) (\S+) (.*?)(?: \((/[^)]*)\))?$', line)
                if not m:
                    continue
                t, kind, name, detail, lane = m.groups()
                self.event(f'{host}:{lane or name}', kind, f'{detail} [{t} on {host}]', key=f'remote|{host}|{line}',
                           name=f'{prefix}:{name}')
            R['offset'] = start_off + len(complete.encode())
            if age > 900:
                self.event(f'{host}:{Path(path).parent}', 'REMOTE-STALE', f'keeper heartbeat on {host} is {age // 60} min old',
                           key=f'remote|{host}|stale|{int(now() // 21600)}', name=f'{prefix}:keeper')
            try:
                rs = json.loads(state_txt) if state_txt.strip() else {}
            except ValueError:
                continue
            pending[host] = {(f'{host}:{e["lane"]}', e['kind']) for e in rs.get('events', {}).values()}
            if age > 900:
                pending[host].add((f'{host}:{Path(path).parent}', 'REMOTE-STALE'))
        return pending

    def notify(self):
        """At most one mail per gap, carrying every event since the last one. A failed send keeps the queue."""
        c, N = self.cfg.get('notify'), self.st['notify']
        if not c or not N.get('queue') or self.dry or not os.access(c['cmd'], os.X_OK):
            return
        if now() - N.get('last', 0) < c.get('min_gap_minutes', 30) * 60:
            return
        q = N['queue']
        subject = f'{self.cfg.get("name", self.repo.name)}/keeper: {len(q)} event{"s" if len(q) != 1 else ""}'
        body = 'Lane keeper events since the last mail:\n\n' + '\n'.join(q[-60:]) + f'\n\nAll events: {self.k / "EVENTS"}\n'
        try:
            ok = subprocess.run([c['cmd'], subject, body], capture_output=True, timeout=90).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        N['last'] = now()
        if ok:
            N['queue'] = []
        self.log(f'NOTIFY {"sent" if ok else "failed"}: {len(q)} events')

    # coordinator
    def coordinator_live(self):
        """Retired IDs never revive; other sessions need a lease, watch, headless PID or recent work."""
        lease = self.lease()
        if lease and not self.lease_is_executor(lease):
            return f'lease {lease["owner"]}'
        retired = mtime(self.k / 'retired')
        ids = retired_ids(self.k / 'retired')
        beat = mtime(self.k / 'watch.heartbeat')
        owner = read_text(self.k / 'watch.heartbeat').split()
        watch_alive = not owner or (len(owner) == 2 and alive(self.k / 'watch.heartbeat', owner[1]))
        if watch_alive and now() - beat < 180 and beat > retired and (not owner or owner[0] not in ids):
            return 'watch heartbeat'
        sid = read_text(self.k / 'coordinator.session')
        if sid not in ids and alive(self.k / 'coordinator.pid') and mtime(self.k / 'coordinator.pid') > retired:
            return 'keeper-started coordinator'
        for f in REG.glob('*.json') if REG.exists() else []:
            if f.stem in ids:
                continue
            try:
                r = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if r.get('repo') != str(self.repo) or not r.get('transcript'):
                continue
            t = transcript_activity(r['transcript'])
            if now() - t < COORD_LIVE and (mtime(f) > retired or t > retired + RETIRE_GRACE):
                return f'session {f.stem[:8]} active'
        return None

    # budget and autonomy (budget.py); a disabled budget allows everything
    def budget_on(self):
        return bool(self.cfg.get('budget', {}).get('enabled'))

    @staticmethod
    def lane_engine(d):
        f = d / 'engine'
        if f.exists():
            return f.read_text().strip() or 'codex'
        return 'claude' if Keeper.claude_lane(d) else 'codex'

    def update_budget(self):
        self.gates, self.autonomous = {}, True
        if not self.budget_on():
            return
        hold_dir = Path(self.cfg['budget'].get('hold_dir', budget.HOLD_DIR))
        if self.cfg['budget'].get('source') == 'holds':
            for e in budget.ENGINES:
                f = hold_dir / f'HOLD-{e}'
                self.gates[e] = (not f.exists(), read_text(f) or 'ok')
            self.autonomous = not (hold_dir / 'HOLD-autonomy').exists()
            return
        P = budget.load()
        for e in budget.ENGINES:
            ok, reason, _ = budget.gate(e, P)
            self.gates[e] = (ok, reason)
            B = self.st.setdefault('budget', {})
            if B.get(e) != ok:
                B[e] = ok
                self.event(self.k, 'BUDGET-OK' if ok else 'BUDGET-HOLD', reason,
                           key=f'budget|{e}|{"ok" if ok else "hold"}|{int(now())}', name=f'budget:{e}')
        self.autonomous, until = budget.autonomy(P)
        holds = {**self.gates, 'autonomy': (self.autonomous, 'paused by the owner (budget.py allow resumes)')}
        if not self.dry:
            budget.write_holds(holds, hold_dir)
            self.mirror_holds(holds)
        A = self.st.setdefault('autonomy', {})
        if self.autonomous and until != float('inf') and until - now() < 3600 and A.get('ending') != until:
            A['ending'] = until
            self.event(self.k, 'AUTONOMY-ENDING', f'autonomy ends {budget.fmt_time(until)}; renew with budget.py allow',
                       key=f'autonomy|ending|{int(until)}', name='autonomy')
        if not self.autonomous and until and A.get('expired') != until:
            A['expired'] = until
            self.event(self.k, 'AUTONOMY-EXPIRED', 'paused by the owner: no new coordinators or lanes until '
                       'budget.py allow; running lanes continue', key=f'autonomy|expired|{int(until)}', name='autonomy')

    def mirror_holds(self, holds):
        """Push hold files to other machines when they change (and hourly, to repair a missed push)."""
        hosts = self.cfg['budget'].get('mirror', [])
        if not hosts:
            return
        sig = json.dumps({k: v[0] for k, v in sorted(holds.items())})
        M = self.st.setdefault('budget_mirror', {})
        for host in hosts:
            if M.get(host, {}).get('sig') == sig and now() - M[host].get('t', 0) < 3600:
                continue
            script = 'mkdir -p ~/.agents/budget; ' + '; '.join(
                f'rm -f ~/.agents/budget/HOLD-{k}' if ok else f'printf %s {shlex.quote(r)} > ~/.agents/budget/HOLD-{k}'
                for k, (ok, r) in sorted(holds.items()))
            try:
                ok = subprocess.run([*SSH, host, script], capture_output=True, timeout=30).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
            if ok:
                M[host] = {'sig': sig, 't': now()}
            else:
                self.log(f'ERROR budget mirror to {host} failed')

    def may_spend(self, engine, d=None, new=False):
        """new=True: a fresh session or coordinator also needs autonomy. Logs a deferral once per reason."""
        if not self.budget_on():
            return True
        ok, reason = getattr(self, 'gates', {}).get(engine, (True, ''))
        if new and not getattr(self, 'autonomous', True):
            ok, reason = False, 'autonomy expired'
        if not ok and d is not None:
            L = self.lane(d)
            if L.get('deferred') != reason:
                L['deferred'] = reason
                self.log(f'DEFERRED {Path(d).name}: {reason}')
        elif ok and d is not None:
            self.lane(d).pop('deferred', None)
        return ok

    def lease(self):
        """keeper/LEASE names who holds integration until when; expired or malformed leases count as absent."""
        try:
            L = json.loads((self.k / 'LEASE').read_text())
            return L if float(L['until']) > now() else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def lease_is_executor(self, lease):
        """A lease owned by a lane folder is an integration lock, not a coordinator: coordinators still start
        (and stay off main) so lanes keep launching while it runs. On 1 Nov 480-min executor leases left
        events and open queue items unhandled for hours."""
        owner = str(lease.get('owner', ''))
        if not owner:
            return False
        dated = re.compile(re.escape(owner) + r'-\d{8}')
        camps = [Path(c) for c in self.cfg.get('campaigns', []) if Path(c).is_dir()]
        if any((c / owner).is_dir() or any(dated.match(d.name) and d.is_dir() for d in c.iterdir()) for c in camps):
            return True
        # A job folder's run.sh that leases under this owner (O=owner or --owner owner) is an executor too,
        # whatever the folder is called; else its lease reads as a live coordinator and none starts.
        named = re.compile(r'(?:\bO=|--owner[ =])["\']?' + re.escape(owner) + r'(?![\w-])')
        for c in camps:
            for script in [*c.glob('*/run.sh'), *c.glob('*/*/run.sh')]:
                try:
                    if named.search(script.read_text(errors='replace')):
                        return True
                except OSError:
                    continue
        return False

    def lease_line(self):
        lease = self.lease()
        hold = self.release_hold()
        held = (f"A release is waiting (keeper/RELEASE-HOLD, until {stamp(hold['until'])}): only {', '.join(hold['owners'])} may "
                "integrate. Do not start integration jobs for other lanes; their work may continue up to READY.\n") if hold else ''
        if not lease or not self.lease_is_executor(lease):
            return held
        return held + (f"Integration is locked by lane {lease['owner']} (keeper/LEASE): do not integrate, commit to main or start "
                "another integrator. Handle the other events and launch open queue items; leave READY events for the lock owner.\n")

    def set_lease(self, owner, minutes, note=''):
        if not owner or not 0 < minutes <= 60:
            raise ValueError('lease duration must be greater than zero and at most 60 minutes; renew as needed')
        L = {'owner': owner, 'until': now() + minutes * 60, 'note': note, 'set': stamp(), 'pid': lease_holder_pid()}
        (self.k / 'LEASE').write_text(json.dumps(L) + '\n')
        self.log(f'LEASE {owner} for {minutes} min{": " + note if note else ""}')

    WAITER_TTL = 150   # a waiter that has not asked again for this long has given up its place (jobs poll every 5–120 s)

    def release_hold(self):
        """keeper/RELEASE-HOLD names the only owners that may take the lease while a release waits for its last lanes.
        22–23 Nov 2026: release 20 waited eight hours for one lane while ten new lanes and the importer took the lease."""
        try:
            H = json.loads((self.k / 'RELEASE-HOLD').read_text())
            return H if float(H['until']) > now() and isinstance(H['owners'], list) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def set_release_hold(self, owners, minutes, note=''):
        if not owners or not 0 < minutes <= 720:
            raise ValueError('a release hold names at least one owner and lasts at most 720 minutes; renew as needed')
        H = {'owners': sorted(set(owners)), 'until': now() + minutes * 60, 'note': note, 'set': stamp()}
        (self.k / 'RELEASE-HOLD').write_text(json.dumps(H) + '\n')
        self.log(f'RELEASE-HOLD for {minutes:g} min, owners {", ".join(H["owners"])}{": " + note if note else ""}')

    def clear_release_hold(self):
        (self.k / 'RELEASE-HOLD').unlink(missing_ok=True)
        self.st.setdefault('capacity', {}).pop('release_hold_held', None)
        self.st['events'].pop('capacity-held|release-hold', None)
        self.log('RELEASE-HOLD cleared')

    def freeze_state(self):
        """keeper/FREEZE pauses headless coordinator starts and IDLE-CAPACITY while an interactive captain or explicit freeze owns the repo."""
        with open(self.k / 'freeze.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                F = json.loads((self.k / 'FREEZE').read_text())
                if F.get('ended') or not isinstance(F.get('owner'), str) or not F['owner'].strip():
                    return None
                try:
                    raw_lease = json.loads((self.k / 'LEASE').read_text())
                except (OSError, ValueError):
                    raw_lease = {}
                if not isinstance(raw_lease, dict):
                    raw_lease = {}
                matching = raw_lease.get('owner') == F['owner']
                lease_until = float(raw_lease['until']) if matching else float(F.get('captain_lease_until', 0))
                if lease_until:
                    # A captain baton follows its lease, not the original freeze
                    # timer. Keep a live renewed captain; recover a stalled one even
                    # when its process still exists or its freeze lasts six hours.
                    if matching and lease_until > now() and alive(self.k / 'LEASE', raw_lease.get('pid')):
                        return {**F, 'until': max(float(F['until']), lease_until)}
                    activity = max(lease_until, mtime(self.k / 'FREEZE'))
                    commit = subprocess.run(['git', '-C', str(self.repo), 'log', '-1', '--format=%ct'],
                                            capture_output=True, text=True, timeout=5)
                    if commit.returncode == 0:
                        activity = max(activity, float(commit.stdout.strip() or 0))
                    sid = F.get('session')
                    if sid:
                        try:
                            registration = json.loads((REG / (sid + '.json')).read_text())
                            activity = max(activity, transcript_activity(registration.get('transcript', '')))
                        except (OSError, ValueError):
                            pass
                    if now() < activity + 3600:
                        return {**F, 'until': activity + 3600}
                    # Lapse is final: later commits/turns cannot revive this baton.
                    (self.k / 'FREEZE').write_text(json.dumps({**F, 'ended': True}) + '\n')
                    return None
                return F if float(F['until']) > now() else None
            except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
                return None

    def set_freeze(self, owner, minutes, note=''):
        owner = (owner or '').strip()
        if not owner or not 0 < minutes <= 1440:
            raise ValueError('a freeze names an owner and lasts at most 1440 minutes (24 h); renew as needed')
        F = {'owner': owner, 'until': now() + minutes * 60, 'note': note, 'set': stamp()}
        lease = self.lease()
        if lease and lease.get('owner') == owner:
            F['captain_lease_until'] = lease['until']
            F['session'] = os.environ.get('CLAUDE_CODE_SESSION_ID') or os.environ.get('CLAUDE_SESSION_ID') or os.environ.get('CODEX_THREAD_ID')
        with open(self.k / 'freeze.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (self.k / 'FREEZE').write_text(json.dumps(F) + '\n')
        self.log(f'FREEZE by {owner} for {minutes:g} min{": " + note if note else ""}')

    def clear_freeze(self):
        with open(self.k / 'freeze.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (self.k / 'FREEZE').unlink(missing_ok=True)
        self.st.setdefault('capacity', {}).pop('freeze_held', None)
        self.st['events'].pop('capacity-held|freeze', None)
        self.log('FREEZE cleared')

    def lease_waiters(self):
        """Owners refused the lease, oldest first, that asked again within WAITER_TTL."""
        try:
            W = json.loads((self.k / 'LEASE-WAITERS').read_text())
        except (OSError, ValueError):
            return []
        live = [w for w in W if isinstance(w, dict) and w.get('owner') and now() - float(w.get('last', 0)) < self.WAITER_TTL]
        return sorted(live, key=lambda w: float(w.get('first', 0)))

    def _save_waiters(self, waiters):
        (self.k / 'LEASE-WAITERS').write_text(json.dumps(waiters) + '\n')

    def take_lease(self, owner, minutes, note='', queue=True):
        """The command-line route: a live lease held by someone else is refused, not overwritten. On 8 Nov 2026 a lane
        overwrote the standing importer's lease and the importer exited 73 mid-batch. keeper/tick.lock cannot guard this:
        the importer holds it while it calls this command.
        A refused owner keeps its place: a free lease goes to the owner that has waited longest, not to whoever polls
        first (23 Nov 2026: a lane polling each minute lost to quicker pollers for ninety minutes). During a release
        hold only the named owners get a free lease; the current holder may still renew and finish.
        queue=False is for a caller that asks once and exits when refused: it takes no place, so it leaves no
        absent waiter for the others to wait behind."""
        with open(self.k / 'lease.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            holder = self.lease()
            waiters = self.lease_waiters()
            mine = next((w for w in waiters if w['owner'] == owner), None)
            if holder and holder.get('owner') == owner:
                self._save_waiters([w for w in waiters if w is not mine])
                self.set_lease(owner, minutes, note)
                return None
            hold = self.release_hold()
            if hold and owner not in hold['owners']:
                self._save_waiters([w for w in waiters if w is not mine])   # no place in line while the hold excludes it
                return {'owner': 'release hold (' + ', '.join(hold['owners']) + ')', 'until': hold['until'], 'reason': 'hold'}
            if not mine:
                mine = {'owner': owner, 'first': now()}
                if queue: waiters.append(mine)
            mine['last'] = now()
            if holder:
                self._save_waiters(waiters)
                return holder
            ahead = [w for w in waiters if w is not mine and float(w['first']) < float(mine['first'])
                     and (not hold or w['owner'] in hold['owners'])]
            if ahead:
                self._save_waiters(waiters)
                return {'owner': ahead[0]['owner'], 'until': float(ahead[0]['last']) + self.WAITER_TTL, 'reason': 'queue'}
            self._save_waiters([w for w in waiters if w is not mine])
            self.set_lease(owner, minutes, note)
        return None

    def release_orphan_lease(self):
        """Do not let a dead holder suppress coordinators until the lease expires."""
        with open(self.k / 'lease.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lease = self.lease()
            if not lease or 'pid' not in lease:
                return  # old-format leases retain their expiry-only behaviour
            try:
                pid = int(lease['pid'])
                if pid <= 0:
                    return
                os.kill(pid, 0)
                return
            except ProcessLookupError:
                pass
            except (OSError, ValueError, TypeError):
                return  # permission errors and malformed pids do not prove death
            if self.lease_is_executor(lease):
                try:
                    age = now() - time.mktime(time.strptime(lease['set'], '%Y-%m-%d %H:%M:%S'))
                except (KeyError, ValueError, TypeError, OverflowError):
                    return
                if age <= 10 * 60:
                    return
            (self.k / 'LEASE').unlink(missing_ok=True)
            self.log(f"LEASE-ORPHAN owner={lease.get('owner', '')} pid={pid}")

    def release_lease(self):
        (self.k / 'LEASE').unlink(missing_ok=True)
        self.log('LEASE released')

    def handover_problems(self, path=None):
        """A successor reads this first: bounded, and prose a reader can parse (Codex dropped spaces to meet a word cap)."""
        path = path or self.handover()
        if not path:
            return []
        text = read_text(path)
        limit = self.cfg.get('coordinator', {}).get('max_handover_chars', HANDOVER_CHARS)
        problems = []
        if len(text) > limit:
            problems.append(f'{len(text)} characters (limit {limit})')
        words = text.split()
        if words and len(text) / len(words) > 12:
            problems.append(f'{len(text) / len(words):.1f} characters per word: write normally spaced sentences')
        glued = [w for w in words if len(w) > 60 and '/' not in w and '://' not in w]
        if glued:
            problems.append(f'{len(glued)} run-together tokens, e.g. {glued[0][:40]}…')
        return problems

    def schedule_events(self):
        """Fire configured local-time events once per applicable day."""
        fired = self.st.setdefault('schedule_fired', {})
        t = dt.datetime.now()
        for i, S in enumerate(self.cfg.get('schedule', [])):
            try:
                hh, mm = map(int, S['at'].split(':'))
            except (KeyError, ValueError):
                self.log(f'ERROR schedule entry {i}: needs "at": "HH:MM"'); continue
            if S.get('date') and S['date'] != t.strftime('%F'):
                continue
            if S.get('days') and t.strftime('%a') not in S['days']:
                continue
            if (t.hour, t.minute) < (hh, mm):
                continue
            key = f'schedule|{i}|{t:%F}'
            if fired.get(str(i)) == t.strftime('%F'):
                continue
            fired[str(i)] = t.strftime('%F')
            kind = S.get('kind', 'SCHEDULE')
            self.event(self.k, kind, f'{S["at"]} {S.get("note", "")}'.strip(), key=key, name='schedule')

    def retire(self, sid=None):
        """Publish retirement before removing registration: the writer must not recreate it."""
        sid = sid or os.environ.get('CLAUDE_CODE_SESSION_ID') or os.environ.get('CLAUDE_SESSION_ID')
        if sid and not re.fullmatch(r'[0-9A-Za-z-]+', sid):
            raise ValueError('invalid session id')
        with (self.k / 'retired').open('a') as fh:
            fh.write(f'{stamp()} {sid or "-"}\n')
        removed = ''
        if sid:
            f = REG / f'{sid}.json'
            try:
                if json.loads(f.read_text()).get('repo') == str(self.repo):
                    f.unlink(); removed = f'; removed {f}'
            except (OSError, ValueError):
                pass
            # A retired session's lease otherwise counts as a live coordinator until it expires (18 Nov 2026).
            with open(self.k / 'lease.lock', 'w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                holder = self.lease()
                if holder and str(holder.get('owner', '')) in (sid, f'coordinator-{sid[:8]}'):
                    (self.k / 'LEASE').unlink(missing_ok=True)
                    removed += f'; released lease {holder["owner"]}'
        self.log(f'RETIRE coordinator {sid or "(no session id)"}{removed}')

    def handover(self):
        files = [p for p in self.state_dir.glob(self.cfg.get('handover_glob', '*HANDOVER*.md')) if p.is_file()]
        return max(files, key=mtime) if files else None

    def coordinator_hour_tokens(self):
        """Count Codex turns and Claude final usage in recent coordinator logs."""
        total = 0
        for path in self.k.glob('coordinator-*.log'):
            if mtime(path) < now() - 3600:
                continue
            try:
                with path.open(errors='replace') as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                            if row.get('type') == 'turn.completed':
                                when = dt.datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00')).timestamp()
                                if when < now() - 3600 or when > now(): continue
                                usage = row['usage']
                                total += int(usage.get('input_tokens', 0)) + int(usage.get('output_tokens', 0))
                            elif row.get('type') == 'result' and isinstance(row.get('usage'), dict):
                                # Claude's result has cumulative usage and no event timestamp;
                                # the recent log mtime conservatively charges the whole run.
                                usage = row['usage']
                                total += sum(int(usage.get(k, 0)) for k in ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
                        except (ValueError, TypeError, KeyError, AttributeError):
                            continue
            except OSError:
                continue
        return total

    def only_gate_waits(self):
        """An explicit queue wait and the sole unfinished lane's handoff give no idle work.

        Keep this conservative: failures and other event kinds still wake a coordinator.
        A changed queue or handoff is checked again on every tick.
        """
        queue = self.cfg.get('capacity', {}).get('queue')
        if not queue:
            return False
        items = [line for line in read_text(queue).splitlines() if line.lstrip().startswith('- [ ]')]
        if len(items) != 1 or not WAIT_LINE.search(items[0]):
            return False
        lanes = [d for _, ds in self.lanes() for d in ds if not self.final_close(d)]
        if len(lanes) != 1:
            return False
        handoff = lanes[0] / 'HANDOFF.md'
        return bool(handoff.exists() and re.search(r'\b(?:waits? (?:on|for)|blocked (?:on|by)|unmet gate)\b',
                                                  read_text(handoff), re.I))

    def maybe_start_coordinator(self):
        pending = self.st['events']
        c = self.cfg.get('coordinator', {})
        info = set(c.get('info_kinds', INFO_KINDS))
        actionable = [e for e in pending.values() if e.get('kind') not in info]
        if not actionable:
            return
        idle_kinds = {'IDLE-CAPACITY', 'HANDOFF-IDLE'}
        if any(e.get('kind') in idle_kinds for e in actionable) and self.only_gate_waits():
            actionable = [e for e in actionable if e.get('kind') not in idle_kinds]
        if not actionable:
            return
        lease = self.lease()
        if (lease and self.lease_is_executor(lease)
                and all(e.get('kind') in {'READY', 'DONE', 'RELEASED-UNINTEGRATED'} for e in actionable)):
            return
        if c.get('max_starts_per_day') == 0:   # an explicit no-coordinator setting (a remote keeper), not a limit that was hit
            return
        if self.freeze_state():
            return
        live = self.coordinator_live()
        if live:
            return
        engine = c.get('engine', 'claude')
        if not self.may_spend(engine, self.k, new=True):
            return
        if engine not in ('claude', 'codex'):
            raise ValueError('coordinator.engine must be claude or codex')
        S = self.st['coordinator']
        today = time.strftime('%F')
        if S.get('day') != today:
            S['day'], S['starts'] = today, 0
        max_day = c.get('max_starts_per_day')
        if max_day is not None and max_day > 0 and S.get('starts', 0) >= max_day:
            reason = f'coordinator daily budget: {S["starts"]}/{max_day} starts on {today}; actionable events pending'
            self.event(self.k, 'COORDINATOR-RATE-LIMIT', reason, key=f'coordinator-day-rate|{today}', name='coordinator')
            return
        if now() - S.get('last', 0) < c.get('min_gap_minutes', 10) * 60:
            return
        keys = sorted(k for k, e in pending.items() if e.get('kind') not in info)
        key_sigs = [f"{k}@{pending[k].get('t', 0)}" for k in keys]
        same_events = (key_sigs == S['last_key_sigs']) if 'last_key_sigs' in S else (keys == S.get('last_keys'))
        if same_events and S.get('same', 0) >= 2:
            if not S.get('stuck_noted'):
                S['stuck_noted'] = True
                self.log('COORDINATOR-STUCK: two coordinators left the same events pending; waiting for a human or an ack')
                self.event(self.k, 'COORDINATOR-RATE-LIMIT', 'two coordinators left the same actionable events pending; human or ack required', key='coordinator-stuck-notice', name='coordinator')
                (self.k / 'COORDINATOR-STUCK.md').write_text(f'{stamp()}: these events survived two coordinator runs:\n\n'
                                                            + '\n'.join(f'- {pending[k]["kind"]} {pending[k]["lane"]}: {pending[k]["detail"]}' for k in keys) + '\n')
            return
        starts = [t for t in S.get('hour_starts', []) if now() - 3600 < t <= now()]
        S['hour_starts'] = starts
        tokens = self.coordinator_hour_tokens()
        limit_starts = c.get('max_starts_per_hour', 6)
        limit_tokens = c.get('max_tokens_per_hour', 15_000_000)
        if len(starts) >= limit_starts or tokens >= limit_tokens:
            reason = f'coordinator hourly budget: {len(starts)}/{limit_starts} starts, {tokens}/{limit_tokens} tokens; actionable events pending'
            self.event(self.k, 'COORDINATOR-RATE-LIMIT', reason, key=f'coordinator-rate|{int(now() // 3600)}', name='coordinator')
            return
        starts.append(now())
        S['same'] = S.get('same', 0) + 1 if same_events else 1
        S.update(last=now(), last_keys=keys, last_key_sigs=key_sigs, starts=S['starts'] + 1, stuck_noted=False)
        (self.k / 'COORDINATOR-STUCK.md').unlink(missing_ok=True)
        handover = self.handover()
        script = SCRIPTS / 'lane-keeper.py'
        remote = remote_ack_lanes(pending)
        events = '\n'.join(f'- {e["kind"]} {e["lane"]}: {e["detail"]}' + (f'\n  clears only with: {ack_command(e["lane"])}' if e['lane'] in remote else '')
                           for e in pending.values())
        out = self.k / f'coordinator-{time.strftime("%Y%m%d-%H%M")}.log'
        sid = str(uuid.uuid4())
        session_file = out.with_name(out.stem+'-'+sid[:8]+'.session')
        reservation = 'pending-'+sid if engine == 'codex' else sid
        retire = f'python3 {shlex.quote(str(script))} retire --config {shlex.quote(str(self.cfg_path))} --session {sid}'
        if engine == 'codex':
            out = out.with_name(out.stem+'-'+sid[:8]+'.log')
            retire = f'python3 {shlex.quote(str(script))} retire --config {shlex.quote(str(self.cfg_path))} --session "$(cat {shlex.quote(str(session_file))})"'
        queue_path = Path(self.cfg.get("capacity", {}).get("queue", self.state_dir / "QUEUE.md"))
        card = make_card(queue_path, self.state_dir / "INCIDENTS.md")
        prompt = f"""You are the integrator and coordinator for {self.repo}, started headless by lane-keeper at {stamp()} because \
events are pending and no coordinator was live. Read the newest handover first: {handover}. \
The handover and the card below are your orientation, with the repository's required startup reads. This prompt already \
carries the campaign-orchestration and coordinator-hygiene rules, so do not read those SKILL.md files whole, and open \
QUEUE.md and INCIDENTS.md at the item or class an event needs (rg), not whole.

{card}

Pending events (also in {self.k / 'EVENTS'}):
{events}

Handle each event: scope any integration executor to one checkpoint or one failure class; park errors with their reason and continue other work. Never assign the whole unfinished queue to a single fragile executor. Integrate READY checkpoints by the repository's integration rules, review DONE files (a DONE before \
the queue is exhausted is a failure: resume or relaunch the lane), fix or relaunch failed drivers. After handling a \
lane run `python3 {script} ack <lane-dir> "<one line: what you did>"`, or write RETIRED there with the reason. An event of another \
machine clears only when that machine's keeper drops it, so use its host-prefixed path as printed above; acking {self.k} does not clear it.
Git safety: integrate in a worktree you create for it, with the repository's lane command (AGENTS.md; thin lanes), \
never a bare `git worktree add` of the whole repo: six full 8 GB recovery checkouts filled the disk on 1 Nov. Remove \
the worktree when its work is integrated. If you must use the main checkout, run `git status` there \
first, and never run `git reset --hard`, `git checkout -- <path>`, `git restore`, `git stash` or `git clean` in a checkout \
you did not create: other sessions keep uncommitted work in them.
{self.lease_line()}{self.priorities_line()}Do not watch long jobs from this session and do not arm monitors. Start long jobs detached under \
`{SCRIPTS / 'drive-loop.sh'}` in a folder under one of the campaign dirs (use --once for a job that must not rerun on \
failure, such as a release cycle); use subprocess.Popen with stdin=DEVNULL and start_new_session=True, since nohup alone does not leave the tool process group. The keeper reports how they end and starts a coordinator then.
Before you end, write {self.state_dir}/keeper-HANDOVER-<YYYYMMDD-HHMM>.md in normally spaced sentences, at most \
{c.get('max_handover_chars', HANDOVER_CHARS)} characters: what you did, what runs, and for each remaining item the lane that \
owns it or the file it waits on. The next coordinator starts from it. If anything failed or surprised you, append one dated \
entry to {self.state_dir}/INCIDENTS.md (symptom, cause, what would have refused it). If the same kind of failure is \
already in INCIDENTS.md or INCIDENTS-archive/ (search with rg), do not patch this lane privately again: add one line to the \
open «Tooling fixes» item in the queue naming the class and the incident heading, without restating the incident, so a \
tooling lane fixes it once in the shared scripts. Then run `{retire}` and end; \
retire refuses an over-long or run-together handover, so fix it and retire again."""
        self.log(f'COORDINATOR-START ({len(pending)} events; handover {handover and handover.name}) → {out.name}')
        if engine == 'claude':
            self.log(f'COORDINATOR-SESSION {sid}: log {out}; take over with kill -9 <coordinator.pid>, then '
                     f'cd {self.repo} && claude --resume {sid}')
        else:
            self.log(f'COORDINATOR-RESERVATION {reservation}: actual Codex session will be captured in {session_file}; log {out}')
        if self.dry:
            return
        (self.k / 'coordinator-prompt.txt').write_text(prompt)
        (self.k / 'coordinator.session').write_text(reservation + '\n')
        command = self.coordinator_cmd(prompt, sid, c.get('model'))
        if engine == 'codex':
            prompt_file = out.with_suffix('.prompt.txt')
            prompt_file.write_text(prompt)
            command = [*CAFFEINATE, sys.executable, str(SCRIPTS/'codex-coordinator.py'),
                       '--repo', str(self.repo), '--keeper', str(self.k), '--prompt', str(prompt_file),
                       '--out', str(out), '--registry', str(REG), '--reservation', reservation,
                       '--session-file', str(session_file)]
            if c.get('model'): command += ['--model', c['model']]
            if c.get('effort'): command += ['--effort', c['effort']]
        p = subprocess.Popen(command,
                             cwd=self.repo, stdin=subprocess.DEVNULL, stdout=open(out, 'a'), stderr=subprocess.STDOUT,
                             start_new_session=True, env={**os.environ, 'PATH': PATH})
        (self.k / 'coordinator.pid').write_text(str(p.pid))

    def priorities_line(self):
        f = self.state_dir / 'OWNER-PRIORITIES.json'
        return (f'Owner priorities (set by the owner from the dashboard) are in {f}: P0 before P1 before P2 before P3, ahead of '
                'queue order where they name an item; read it, never edit it.\n') if f.exists() else ''

    def lane_dir(self, path):
        d = Path(path).resolve()
        if not any(d.parent == Path(c).resolve() for c in self.cfg.get('campaigns', [])) or not d.is_dir():
            raise ValueError(f'{d} is not a lane folder of this config')
        return d

    def pause(self, d):
        """Pause a repeating driver: STOP ends drive-loop before its next run; PAUSED marks that resume may undo it."""
        spec = driver_spec(d)
        require_lane_workspace(d)
        if '--once' in spec['args']:
            raise ValueError('a --once job cannot be paused; it must not rerun')
        if (d / 'STOP').exists() and not (d / 'PAUSED').exists():
            raise ValueError('already stopped (STOP not written by pause)')
        (d / 'PAUSED').write_text(f'{stamp()} paused by the owner\n')
        (d / 'STOP').write_text(f'{stamp()} paused by the owner (lane-keeper.py resume undoes it)\n')
        self.log(f'PAUSE {d.name}')
        return f'paused {d.name}: its driver stops after the current step'

    def resume_driver(self, d):
        """Undo pause, under the tick lock so a concurrent tick does not report the stop as a finished job."""
        if not (d / 'PAUSED').exists():
            raise ValueError('not paused by lane-keeper.py pause; a STOP from a coordinator stays')
        spec = driver_spec(d)
        require_lane_workspace(d)
        lock = open(self.k / 'tick.lock', 'w')
        for _ in range(40):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except OSError:
                time.sleep(0.5)
        else:
            raise ValueError('the keeper tick is running; try again in a minute')
        try:
            (d / 'STOP').unlink(missing_ok=True)
            (d / 'PAUSED').unlink(missing_ok=True)
            self.log(f'RESUME {d.name}')
            if alive(d / 'driver.pid'):
                return f'resumed {d.name}: its drive-loop was still running and continues'
            self.run(['bash', str(SCRIPTS / 'drive-loop.sh'), *spec['args']], spec['cwd'], d / 'driver.log')
            return f'resumed {d.name}: drive-loop restarted'
        finally:
            lock.close()

    @staticmethod
    def coordinator_cmd(prompt, sid, model=None):
        # without --model a Claude coordinator runs on the account default, the most expensive tier
        pin = ['--model', model] if model and CLAUDE_MODEL.match(model) else []
        return [*CAFFEINATE, 'claude', '-p', prompt, *pin, '--permission-mode', 'bypassPermissions', '--session-id', sid,
                '--output-format', 'stream-json', '--verbose']

    # runaways
    def kill_pids(self, pids, why):
        if self.dry:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for p in pids:
                try: os.kill(p, sig)
                except (ProcessLookupError, PermissionError): pass
            if sig == signal.SIGKILL:
                return
            deadline = now() + self.cfg.get('reap_grace_seconds', 10)
            while now() < deadline:
                left = []
                for p in pids:
                    try: os.kill(p, 0); left.append(p)
                    except (ProcessLookupError, PermissionError): pass
                # a killed child stays a zombie until its (dead) parent's reaper collects it
                left = [p for p in left if 'Z' not in subprocess.run(['ps', '-o', 'stat=', '-p', str(p)],
                                                                     capture_output=True, text=True).stdout]
                if not left: return
                time.sleep(0.5)
            pids = left
            self.log(f'REAP {why}: SIGKILL {pids}')

    def reap(self, table, pid, protected, kind):
        targets = {pid} | descendants(table, [pid])
        if table[pid]['pgid'] == pid:
            targets |= {p for p, r in table.items() if r['pgid'] == pid}
        targets -= protected
        for p in sorted(targets):
            r = table[p]
            self.log(f'REAP {kind} {p} rss={r["rss"] // 1024}M age={r["age"] // 60}m {r["cmd"][:300]}')
        self.kill_pids(sorted(targets), kind)

    def runaway_event(self, seen, kind, pid, r, detail, reaping):
        key = f'{kind}|{pid}|{hashlib.sha1(r["cmd"].encode()).hexdigest()[:8]}'
        if key in seen:
            return False
        seen[key] = now()
        label = 'reaping ' if reaping else 'would reap ' if self.dry and self.cfg.get('reap_orphans') else ''
        self.event(self.k, kind, f'{label}pid {pid} rss={r["rss"] // 1024}M '
                   f'age={r["age"] // 60}m {detail} {r["cmd"][:200]}', key=f'runaway|{key}', name='machine')
        return True

    def runaways(self):
        c = self.cfg
        reap = bool(c.get('reap_orphans')) and not self.dry
        table = ps_table()
        seen = self.st.setdefault('runaways', {})
        for key in list(seen):
            kind, _, rest = key.partition('|')
            pid = rest.split('|')[0]
            if kind == 'resource' and now() - seen[key] > 86400 or kind != 'resource' and int(pid) not in table:
                del seen[key]
        sessions = [p for p, r in table.items() if session_proc(r['cmd'])]
        tracked = [self.k / 'coordinator.pid']
        lanes = [(C, d) for C, ds in self.lanes() for d in ds]
        for _, d in lanes:
            # Unverified legacy PID markers may protect a process, never authorize a kill.
            folders = [d] + [p for p in d.iterdir() if p.is_dir() and not p.is_symlink()]
            # Any *.pid (driver2.pid of a relaunched waiter, 21 and 24 Nov) protects; only pid/driver.pid drive lane logic.
            tracked += [d / 'pid', *(f for p in folders for f in sorted(p.glob('*.pid')))]
        # A pid file holding 1 (init) would make every orphan a descendant of a tracked pid.
        tracked_pids = [int(t) for t in map(read_text, tracked) if t.isdigit() and int(t) != 1]
        # Detached release wrappers can legitimately have ppid 1. Protect the
        # holder's ancestors and descendants, including the heavy-slot wrapper.
        hold = read_text(self.state_dir / 'RELEASE-CYCLE-RUNNING')
        release_pid = re.search(r'^pid=(\d+)$', hold, re.M)
        holders = [int(release_pid[1])] if release_pid else []
        heavy_pid = read_text(self.state_dir / '.heavy.exclusive/pid')
        if heavy_pid.isdigit(): holders.append(int(heavy_pid))
        release_chain = set()
        for pid in holders:
            if pid in table:
                release_chain.update([pid, *ancestors(table, pid)])
        # Do not traverse descendants of pid 1: that would protect all orphans.
        roots_to_protect = release_chain - {1}
        # Deliberately detached long jobs (seal-to-box archiving, sleepsafe runs named in "protect_patterns") outlive
        # the session that started them; reaping one half-way loses hours of upload (1 Nov: a 5.3 GB lane seal).
        keep_alive = re.compile('|'.join(c.get('protect_patterns', PROTECT_PATTERNS)))
        roots_to_protect |= {p for p, r in table.items() if p != 1 and keep_alive.search(r['cmd'])}
        release_protected = roots_to_protect | descendants(table, roots_to_protect)
        protected = ({os.getpid(), *ancestors(table, os.getpid())}
                     | descendants(table, [os.getpid(), *sessions, *tracked_pids])
                     | release_protected)
        roots = [str(self.repo / '.claude/worktrees'), str(self.repo / '.codex/worktrees'),
                 *map(str, c.get('campaigns', [])), *map(str, c.get('worktree_roots', []))]
        roots = [r.rstrip('/') + '/' for r in roots]
        preview = re.compile('|'.join(c.get('preview_patterns', PREVIEW_PATTERNS)))
        old = [p for p, r in table.items() if p not in protected and r['ppid'] == 1
               and r['age'] >= c.get('orphan_age_minutes', 30) * 60]
        # Even argv-matched orphans need cwd evidence: their owner may still be working in that tree.
        interactive = [p for p, r in table.items() if session_proc(r['cmd'], INTERACTIVE_NAMES)]
        cwd = proc_cwds([*old, *interactive])
        worktree_roots = [self.repo / '.claude/worktrees', self.repo / '.codex/worktrees',
                          *map(Path, c.get('worktree_roots', []))]

        def worktree(where):
            path = Path(where).resolve() if where else None
            if path is None:
                return None
            for parent in [path, *path.parents]:
                if (parent / '.git').exists() or parent.parent in worktree_roots:
                    return parent
            return None

        active_trees = {worktree(cwd.get(p)) for p in interactive}
        # State folders and worktrees normally share a name; registry paths also cover renamed trees.
        registry = Path(os.environ.get('LANE_REGISTRY_DIR', Path.home() / '.agents/lanes'))
        for _, lane in lanes:
            if now() - max(newest_in(folder) for folder in driver_dirs(lane)) > 1800:
                continue
            for root in worktree_roots:
                tree = root / lane.name
                if tree.is_dir():
                    active_trees.add(tree.resolve())
            try:
                row = json.loads((registry / (lane.name + '.json')).read_text())
                if isinstance(row, dict) and isinstance(row.get('path'), str) and row['path']:
                    active_trees.add(Path(row['path']).resolve())
            except (OSError, ValueError, TypeError):
                pass
        active_trees.discard(None)
        cwd_protected = {p for p in old if worktree(cwd.get(p)) in active_trees}
        protected |= cwd_protected | descendants(table, cwd_protected)

        def under(p, paths):
            where = cwd.get(p, '') + '/'
            return any(x in table[p]['cmd'] or where.startswith(x) for x in paths)

        # A STOP applies only to this lane. Independently owned descendant lanes
        # remain protected even when a historical wrapper started them.
        owned = []
        for _, lane in lanes:
            for folder in driver_dirs(lane):
                value = read_text(folder / 'driver.pid')
                if value.isdigit() and int(value) in table and owns_process(folder, int(value), table[int(value)]['cmd']):
                    owned.append((lane, int(value)))
        protected |= descendants(table, [pid for _, pid in owned])
        # A drive-loop deeper than driver_dirs (<lane>/<work>/reading-job) is only protected, never given STOP or
        # resume handling, and only when its own driver.pid and driver.cmd prove it (19 Nov 12:21 reap).
        lane_roots = [str(lane.resolve()).rstrip('/') + '/' for _, lane in lanes]
        for p, r in table.items():
            state = re.search(r'drive-loop\.sh\s+(?:--once\s+)?(/\S+)', r['cmd'])
            if (p not in protected and state and any(str(Path(state[1]).resolve()).startswith(x) for x in lane_roots)
                    and read_text(Path(state[1]) / 'driver.pid') == str(p) and owns_process(Path(state[1]), p, r['cmd'])):
                protected |= {p} | descendants(table, [p])
        # STOPPED-BUT-RUNNING
        for root, d in [(d, p) for _, d in lanes for p in driver_dirs(d)]:
            stop = root / 'STOP'
            if not stop.exists() or now() - mtime(stop) < 600 or not alive(d / 'driver.pid'):
                continue
            pid = int(read_text(d / 'driver.pid'))
            if pid not in table:
                continue
            if not owns_process(d, pid, table[pid]['cmd']):
                self.event(root, 'DRIVER-OWNER', 'STOP reap refused: process ownership differs for ' + str(d))
                continue
            group = [pid]
            tree = descendants(table, group)
            foreign = [p for owner, p in owned if owner != root]
            keep = (protected - tree) | release_protected | set(foreign) | descendants(table, foreign)
            for p in group:
                if p in release_protected: continue
                if self.runaway_event(seen, 'STOPPED-BUT-RUNNING', p, table[p], f'lane {d.name} STOP {stamp(mtime(stop))}', reap) and reap:
                    self.reap(table, p, keep, 'STOPPED-BUT-RUNNING')
        # STALE-PREVIEW
        preview_roots = [str(self.repo).rstrip('/') + '/', *roots]
        for p, r in table.items():
            if p in protected or not preview.search(r['cmd']) or r['age'] < c.get('preview_age_hours', 6) * 3600:
                continue
            if not any(x in r['cmd'] for x in preview_roots):
                continue
            if any(session_proc(table[a]['cmd'], INTERACTIVE_NAMES) for a in ancestors(table, p) if a in table):
                continue
            if self.runaway_event(seen, 'STALE-PREVIEW', p, r, '', reap) and reap:
                self.reap(table, p, protected, 'STALE-PREVIEW')
        # ORPHAN
        for p in old:
            if p in protected or preview.search(table[p]['cmd']) or not under(p, roots):
                continue
            if self.runaway_event(seen, 'ORPHAN', p, table[p], f'cwd={cwd.get(p, "?")}', reap) and reap:
                self.reap(table, p, protected, 'ORPHAN')
        self.resource_floor(seen, table, c)

    def resource_floor(self, seen, table, c):
        """Unacked: at most hourly. Acked: quiet until a reason is new or floor_step_gb (default a full GB) worse than at the ack.
        An ack covers only what an event reported. A reason leaves the acked values once it clears its limit by a
        full GB, so a value hovering at the limit raises once rather than on every crossing."""
        free, swap = disk_free_gb(self.repo), swap_used_gb()
        floor, ceiling = c.get('disk_floor_gb', 30), c.get('swap_ceiling_gb', 20)
        reasons, measured = [], {}
        if free < floor:
            reasons.append(f'free disk {free:.1f} GB < {floor} GB'); measured['disk'] = free
        if swap is not None and swap > ceiling:
            reasons.append(f'swap used {swap:.1f} GB > {ceiling} GB'); measured['swap'] = swap
        F = self.st.get('resource_floor')
        if F is None:   # state written before acks were remembered: its last raise is in the hourly keys
            F = self.st['resource_floor'] = {'raised': max((t for k, t in seen.items() if k.startswith('resource|')), default=0), 'acked': {}}
        unacked = F['raised'] > 0 and self.acked(self.k) <= F['raised']
        if F['raised'] > 0 and not unacked:
            kept = {k: v for k, v in F['acked'].items() if k not in measured}
            reported = F.pop('reported', None)
            if reported is None:   # raised before reports were stored: the migrated ack covers today's values
                F['acked'] = {**kept, **measured}
            else:
                current = {'disk': free, 'swap': swap}
                better = {'disk': max, 'swap': min}
                F['acked'] = {**kept, **{k: v if current[k] is None else better[k](v, current[k]) for k, v in reported.items()}}
            F['raised'] = 0
        cleared = {'disk': free >= floor + 1, 'swap': swap is not None and swap <= ceiling - 1}
        F['acked'] = {k: v for k, v in F['acked'].items() if not cleared[k]}
        A = F['acked']
        step = c.get('floor_step_gb', 1)
        due = 'disk' in measured and ('disk' not in A or A['disk'] - measured['disk'] >= min(step, A['disk'] / 2)) or \
              'swap' in measured and ('swap' not in A or measured['swap'] - A['swap'] >= step)
        hour = f'resource|{time.strftime("%Y%m%d%H", time.localtime(now()))}'
        if not reasons or (unacked and hour in seen) or not (unacked or due):
            return
        key = f'{hour}|{int(now())}' if hour in seen else hour
        seen[hour] = F['raised'] = now()
        F['reported'] = dict(measured)
        self.event(self.k, 'RESOURCE-FLOOR', '; '.join(reasons) + f'; top: {top_processes(table)}; largest: '
                   f'{largest_dirs(c.get("disk_watch", []))}', key=f'runaway|{key}', name='machine')

    def running_lanes(self):
        # Only lanes launched from a brief count toward target_lanes: integrate, pool and factory job drivers
        # also hold driver.pid, and on 21 Nov 2026 they filled the target while one agent lane worked.
        return [d for C, ds in self.lanes() for d in ds if (C / 'briefs' / f'{d.name}.md').exists()
                and (alive(d / 'pid') or any(alive(p / 'driver.pid') for p in driver_dirs(d)))]

    def capacity_event(self):
        c = self.cfg.get('capacity') or {}
        q = Path(c['queue']) if c.get('queue') else None
        if not q or not q.exists():
            return
        open_items = [l for l in read_text(q).splitlines() if l.lstrip().startswith('- [ ]') and not WAIT_LINE.search(l)]
        running = len(self.running_lanes())
        target = c.get('target_lanes', 4)
        C = self.st.setdefault('capacity', {})
        if not open_items or running >= target:
            C.pop('held', None)
            C.pop('limits_held', None)
            C.pop('freeze_held', None)
            C.pop('release_hold_held', None)
            self.st['events'].pop('capacity-held|budget', None)
            self.st['events'].pop('capacity-held|limits', None)
            self.st['events'].pop('capacity-held|freeze', None)
            self.st['events'].pop('capacity-held|release-hold', None)
            return
        F = self.freeze_state()
        if F:
            if not C.get('freeze_held'):
                C['freeze_held'] = now()
                note = f' ({F["note"]})' if F.get('note') else ''
                self.event(q.parent, 'CAPACITY-HELD', f'{running} of {target} lanes running, {len(open_items)} open queue '
                           f'items, held by freeze ({F["owner"]} until {stamp(F["until"])}{note})',
                           key='capacity-held|freeze', name='queue')
            return
        C.pop('freeze_held', None)
        self.st['events'].pop('capacity-held|freeze', None)
        H = self.release_hold()
        if H:
            if not C.get('release_hold_held'):
                C['release_hold_held'] = now()
                note = f' ({H["note"]})' if H.get('note') else ''
                self.event(q.parent, 'CAPACITY-HELD', f'{running} of {target} lanes running, {len(open_items)} open queue '
                           f'items, held by release-hold ({", ".join(H["owners"])} until {stamp(H["until"])}{note})',
                           key='capacity-held|release-hold', name='queue')
            return
        C.pop('release_hold_held', None)
        self.st['events'].pop('capacity-held|release-hold', None)
        gates = getattr(self, 'gates', {})
        held = {e: gates[e][1] for e in budget.ENGINES if e in gates and not gates[e][0]} if self.budget_on() else {}
        if held and len(held) == len(budget.ENGINES):
            C.pop('limits_held', None)
            self.st['events'].pop('capacity-held|limits', None)
            if not C.get('held'):   # one line when capacity becomes held, none per tick
                C['held'] = now()
                self.event(q.parent, 'CAPACITY-HELD', f'{running} of {target} lanes running, {len(open_items)} open queue '
                           f'items, but every engine is held by budget: ' + '; '.join(held.values()),
                           key='capacity-held|budget', name='queue')
            return
        C.pop('held', None)
        self.st['events'].pop('capacity-held|budget', None)
        # Check host disk/memory room before waking a coordinator for IDLE-CAPACITY (29 Nov 2026:
        # 46 Opus coordinators spawned in 10 h while disk sat below the floor, 56% pure ack no-ops).
        limits_file = c.get('limits_file')
        if limits_file and Path(limits_file).is_file():
            try:
                import limits as host_limits
                has_room, why = host_limits.room(tier=c.get('limits_tier', 'lane'), path=limits_file)
            except Exception as exc:
                has_room, why = False, f'limits check error: {exc}'
            if not has_room:
                if not C.get('limits_held'):
                    C['limits_held'] = now()
                    self.event(q.parent, 'CAPACITY-HELD', f'{running} of {target} lanes running, {len(open_items)} open queue '
                               f'items, held by host limits: {why}',
                               key='capacity-held|limits', name='queue')
                return
        C.pop('limits_held', None)
        self.st['events'].pop('capacity-held|limits', None)
        if now() - C.get('last', 0) < c.get('every_minutes', 60) * 60:
            return
        C['last'] = now()
        # Stable key so COORDINATOR-STUCK deduplication applies instead of spawning every tick.
        self.event(q.parent, 'IDLE-CAPACITY', f'{running} of {target} lanes running; {len(open_items)} open queue items in '
                   f'{q}: launch the next ones (mark «- [~] … → lane»), within the budget', key='capacity|queue',
                   name='queue')

    def disk_hooks(self):
        """Repo-owned disk commands: "disk_hooks": {"hourly": [argv], "on_floor": [argv]} (argv lists, run in the repo)."""
        H = self.cfg.get('disk_hooks') or {}
        D = self.st.setdefault('disk_hooks', {})
        # A reap beside a release export stole its CPU and disk three times on 13 Nov; the cycle's own guard handles disk.
        hold = Path(self.cfg.get('disk_hooks_pause_file', self.state_dir / 'RELEASE-CYCLE-RUNNING'))
        holder = re.search(r'^pid=(\d+)', read_text(hold) or '', re.M)
        if holder and alive(hold, holder.group(1)):
            return
        floor = disk_free_gb(str(self.repo)) < self.cfg.get('disk_floor_gb', 30)
        due = [('hourly', 3600)] + ([('on_floor', 3600)] if floor else [])
        for name, gap in due:
            if not H.get(name) or now() - D.get(name, 0) < gap:
                continue
            pidfile = self.k / f'disk-hook-{name}.pid'
            if alive(pidfile):   # a du over a large tree can outlast the gap; never stack a second one
                continue
            D[name] = now()
            script = '; '.join(shlex.join(argv) for argv in H[name])   # each runs whatever the previous returned
            if self.dry:
                self.log(f'DISK-HOOK {name}: {script}'); continue
            # Detached: a slow hook held the tick (and every event behind it) for up to 30 min (22:36 and 04:04, 3 Nov).
            try:
                with open(self.k / f'disk-hook-{name}.log', 'a') as out:
                    p = subprocess.Popen(['/bin/sh', '-c', script], cwd=self.repo, stdout=out, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, 'PATH': PATH})
                pidfile.write_text(f'{p.pid}\n')
                self.log(f'DISK-HOOK {name} started pid {p.pid}: {script[:120]}')
            except OSError as e:
                self.log(f'ERROR disk hook {name}: {e!r}')

    def prune_state(self):
        """Move old incidents and done queue items to their archives every few hours (config "prune")."""
        c = self.cfg.get('prune', {})
        if c is False or (isinstance(c, dict) and c.get('enabled') is False):
            return
        c = c if isinstance(c, dict) else {}
        stamp = self.k / 'prune.stamp'
        if stamp.exists() and time.time() - stamp.stat().st_mtime < c.get('every_hours', 6) * 3600:
            return
        stamp.touch()
        queue = self.cfg.get('capacity', {}).get('queue')
        for line in state_prune.prune(self.state_dir, c.get('incident_days', 2), c.get('incident_entries', 40), queue=queue):
            self.log(f'PRUNE {line}')

    def tick(self):
        lock = open(self.k / 'tick.lock', 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        (self.k / 'heartbeat').touch()
        self.release_orphan_lease()
        try:
            self.update_budget()
        except Exception as e:   # a budget fault must not stop lanes: fall back to allowing
            self.gates, self.autonomous = {}, True
            self.log(f'ERROR budget: {e!r}')
        for C, ds in self.lanes():
            (C / '.watcher-heartbeat').touch()   # launch.sh refuses without it: the keeper now runs the cost guard
            self.costguard(C, [d.name for d in ds if alive(d / 'pid')])
            for d in ds:
                try:
                    self.tend(C, d)
                except Exception as e:  # one lane's odd files must not stop the others
                    self.log(f'ERROR {d.name}: {e!r}')
        try:
            self.runaways()
        except Exception as e:
            self.log(f'ERROR runaways: {e!r}')
        try:
            self.disk_hooks()
        except Exception as e:
            self.log(f'ERROR disk hooks: {e!r}')
        try:
            self.prune_state()
        except Exception as e:
            self.log(f'ERROR prune: {e!r}')
        self.check_release_scope()
        try:
            self.released_unintegrated()
        except Exception as e:
            self.log(f'ERROR released lanes: {e!r}')
        self.schedule_events()
        try:
            self.capacity_event()
        except Exception as e:
            self.log(f'ERROR capacity: {e!r}')
        self.clear_events(self.pull_remote())
        self.maybe_start_coordinator()
        self.notify()
        try:
            import report
            report.tick(self)
        except Exception as e:
            self.log(f'ERROR report: {e!r}')
        self.save()


def remote_ack_lanes(events):
    """Host-prefixed lanes of mirrored events that an ack can clear; REMOTE-STALE clears with the remote heartbeat."""
    return sorted({e['lane'] for k, e in events.items() if k.startswith('remote|') and e.get('kind') != 'REMOTE-STALE'})


def worker_ack_refusal(folder):
    """Self-contained so remote ack uses this exact guard before writing HANDLED."""
    import os
    from pathlib import Path
    import subprocess
    import time
    d = Path(folder)
    handoffs = list(d.glob('HANDOFF*.md'))
    # The campaign root holds QUEUE.md and receives queue events; notes there are not a worker's handoff.
    if not handoffs or (d / 'DONE.md').exists() or (d / 'QUEUE.md').is_file():
        return None
    latest = max(p.stat().st_mtime for p in handoffs)
    retired = d / 'RETIRED'
    if retired.is_file() and retired.read_text().strip() and retired.stat().st_mtime >= latest:
        return None
    # A stale/dead pid or an older running session is not a relaunch.
    for marker in [d / 'pid', d / 'driver.pid', *d.glob('*/driver.pid'), *d.glob('jobs/*/driver.pid')]:
        try:
            written = marker.stat().st_mtime
            pid = int(marker.read_text().strip())
            # A worker starts its detached job before writing the handoff, so a live driver counts at any age.
            if pid <= 1 or (marker.name != 'driver.pid' and written <= latest):
                continue
            os.kill(pid, 0)
            raw = subprocess.run(['ps', '-o', 'lstart=', '-p', str(pid)], capture_output=True, text=True).stdout
            started = time.mktime(time.strptime(' '.join(raw.split()), '%a %b %d %H:%M:%S %Y'))
            if started <= written + 5:
                return None
        except (OSError, ValueError):
            continue
    return ('ack refused: worker has HANDOFF.md and no DONE.md; write RETIRED with the retirement reason '
            'after the handoff, or relaunch the worker/driver before ack')


def ack_command(lane):
    return f'python3 {shlex.quote(str(SCRIPTS / "lane-keeper.py"))} ack {shlex.quote(lane)} "<what you did>"'


def main():
    args = sys.argv[1:]
    mode = args.pop(0) if args else 'status'
    cfg = DEFAULT_CONFIG
    if '--config' in args:
        i = args.index('--config')
        if i + 1 >= len(args) or args[i + 1].startswith('--'):
            print('--config needs a file path', file=sys.stderr)
            sys.exit(2)
        cfg = Path(args[i + 1]); del args[i:i + 2]
    dry = '--dry-run' in args
    if mode == 'ack':
        local_only = '--local-only' in args
        if local_only:
            args.remove('--local-only')
        host, sep, rpath = args[0].partition(':')
        if sep and rpath.startswith('/') and '/' not in host:
            import inspect
            program = inspect.getsource(worker_ack_refusal) + r"""
import sys
from pathlib import Path
reason = worker_ack_refusal(sys.argv[1])
if reason:
    print(reason)
    sys.exit(2)
(Path(sys.argv[1]) / 'HANDLED').write_text(sys.argv[2] + '\n')
"""
            # Forward the same guard; a raw ssh write would bypass the local refusal.
            command = shlex.join(['python3', '-c', program, rpath, f'{stamp()} {" ".join(args[1:])}'])
            r = subprocess.run([*SSH, host, command])
            print(f'acked {host}:{Path(rpath).name}' if r.returncode == 0 else f'ack failed on {host} (exit {r.returncode})')
            sys.exit(r.returncode)
        d = Path(args[0]).resolve()
        if reason := worker_ack_refusal(d):
            print(reason)
            sys.exit(2)
        try:
            mirrored = json.loads((d / 'state.json').read_text()).get('events', {})
        except (OSError, ValueError):
            mirrored = {}
        lanes = remote_ack_lanes(mirrored)
        if lanes and not local_only:
            print(f'ack refused: {d} has events of another machine, and an ack here does not clear them. Run:')
            print('\n'.join(f'  {ack_command(lane)}' for lane in lanes))
            print("If you only mean this machine's events, add --local-only.")
            sys.exit(2)
        (d / 'HANDLED').write_text(f'{stamp()} {" ".join(args[1:])}\n')
        print(f'acked {d.name}')
        for k, e in mirrored.items():
            if not k.startswith('remote|'):
                print(f'  clears {e["kind"]} {e.get("name", "")}: {str(e.get("detail", ""))[:120]}')
        return
    K = Keeper(cfg, dry)
    if mode == 'tick':
        K.tick()
    elif mode == 'watch':
        ev = K.k / 'EVENTS'
        ev.touch()
        pos = ev.stat().st_size
        started = now()
        sid = os.environ.get('CLAUDE_CODE_SESSION_ID') or os.environ.get('CLAUDE_SESSION_ID') or '-'
        beat = K.k / 'watch.heartbeat'
        owner = f'{sid} {os.getpid()}\n'
        try:
            while True:
                if sid in retired_ids(K.k / 'retired') or mtime(K.k / 'retired') > started:
                    print('retired: this watch stops so the keeper can start a successor'); return
                beat.write_text(owner)
                if ev.stat().st_size > pos:
                    with open(ev) as fh:
                        fh.seek(pos); sys.stdout.write(fh.read()); sys.stdout.flush(); pos = fh.tell()
                time.sleep(30)
        finally:
            if read_text(beat) == owner.strip():
                beat.unlink(missing_ok=True)
    elif mode == 'retire':
        sid = args[args.index('--session') + 1] if '--session' in args else None
        problems = [] if '--force' in args else K.handover_problems()
        if problems:
            print(f'retire refused: handover {K.handover()} has ' + '; '.join(problems) + '. Rewrite it and retire again.')
            sys.exit(2)
        K.retire(sid)
    elif mode == 'lease':
        import argparse
        parser = argparse.ArgumentParser(prog='lane-keeper.py lease')
        parser.add_argument('--owner')
        parser.add_argument('--minutes', type=float)
        parser.add_argument('--note', default='')
        parser.add_argument('--release', action='store_true')
        parser.add_argument('--no-queue', action='store_true')
        options = parser.parse_args(args)
        if options.release:
            if options.minutes is not None or options.no_queue or options.note:
                parser.error('--release accepts only --owner')
            holder = K.lease()
            if options.owner and holder and holder.get('owner') != options.owner:
                print(f"lease held by {holder.get('owner')}, not {options.owner}: left in place")
                sys.exit(1)
            K.release_lease(); return
        if not options.owner or not options.owner.strip() or options.minutes is None or not 0 < options.minutes <= 60:
            parser.error('lease needs --owner NAME --minutes N (greater than zero, at most 60), or --release')
        holder = K.take_lease(options.owner, options.minutes, options.note, queue=not options.no_queue)
        if holder:
            how = {'hold': 'reserved by', 'queue': 'queued behind'}.get(holder.get('reason'), 'held by')
            print(f"lease refused: {how} {holder.get('owner')} until {time.strftime('%H:%M:%S', time.localtime(float(holder['until'])))}", file=sys.stderr)
            sys.exit(3)   # busy, queued or reserved: release_ship.sh and job loops wait on 3
    elif mode == 'release-hold':
        opt = lambda f, d=None: args[args.index(f) + 1] if f in args else d
        if '--clear' in args:
            K.clear_release_hold(); return
        if not opt('--owners') or not opt('--minutes'):
            H = K.release_hold()
            print(f'release hold: {", ".join(H["owners"])} until {stamp(H["until"])} {H.get("note", "")}' if H else 'no release hold')
            return
        try:
            K.set_release_hold([o for o in opt('--owners').split(',') if o], float(opt('--minutes')), opt('--note', ''))
        except ValueError as e:
            sys.exit(f'release-hold refused: {e}')
    elif mode == 'freeze':
        opt = lambda f, d=None: args[args.index(f) + 1] if f in args else d
        if '--clear' in args:
            K.clear_freeze(); return
        if not opt('--owner') or not opt('--minutes'):
            F = K.freeze_state()
            print(f'freeze: {F["owner"]} until {stamp(F["until"])} {F.get("note", "")}' if F else 'no freeze')
            return
        try:
            K.set_freeze(opt('--owner'), float(opt('--minutes')), opt('--note', ''))
        except ValueError as e:
            sys.exit(f'freeze refused: {e}')
    elif mode in ('pause', 'resume'):
        try:
            d = K.lane_dir(args[0])
            print(K.pause(d) if mode == 'pause' else K.resume_driver(d))
        except (IndexError, ValueError, OSError) as e:
            sys.exit(f'{mode} refused: {e}')
    elif mode == 'status':
        print(f'keeper heartbeat {now() - mtime(K.k / "heartbeat"):.0f}s ago; coordinator live: {K.coordinator_live()}')
        L = K.lease()
        if L:
            print(f'lease: {L["owner"]} until {stamp(L["until"])} {L.get("note", "")}')
        H = K.release_hold()
        if H:
            print(f'release hold: {", ".join(H["owners"])} until {stamp(H["until"])} {H.get("note", "")}')
        F = K.freeze_state()
        if F:
            print(f'freeze: {F["owner"]} until {stamp(F["until"])} {F.get("note", "")}')
        for w in K.lease_waiters():
            print(f'lease waiter: {w["owner"]} since {stamp(w["first"])}')
        for name in ('retired', 'coordinator.session'):
            if (K.k / name).exists():
                print(f'{name}: {(K.k / name).read_text().strip()}')
        for e in K.st['events'].values():
            print(f'  {e["kind"]:14} {e.get("name") or Path(e["lane"]).name}: {e["detail"]}')


if __name__ == '__main__':
    main()
