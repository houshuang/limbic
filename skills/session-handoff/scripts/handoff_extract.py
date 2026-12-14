#!/usr/bin/env python3
"""Pull the verbatim record of a Claude Code or Codex session for a session handoff.

    handoff_extract.py [SESSION]                 the user's own words, files, commits, agents
    handoff_extract.py SESSION --pasted DIR      also copy the files the user pasted into DIR
    handoff_extract.py SESSION --at 2026-11-04T21:20 [--context 3]
                                                 the exchange around a moment, for a successor
                                                 following a link in a handoff

SESSION is a session id (or its first 8+ characters) or a transcript path. Without it the
current session is used ($CLAUDE_CODE_SESSION_ID, or the newest transcript for this folder).
Nothing is indexed; the output goes to stdout. Only --pasted copies files, into the folder named.
"""
import argparse, datetime as dt, glob, json, os, re, shutil, sys
from pathlib import Path

CLAUDE = Path.home() / '.claude/projects'
CODEX = Path.home() / '.codex/sessions'
NOISE = ('<local-command', '<command-name>', '<task-notification', '<teammate-message',
         'Caveat:', '[Request interrupted', '# AGENTS.md instructions', '<environment_context',
         '<user_instructions', '<turn_aborted', '<subagent_notification', '{"type":"idle_notification"',
         'Another Claude session sent a message')
COMPACT = 'This session is being continued from a previous conversation'
LONG = 1200
INSTALLED = '~/src/limbic/skills/session-handoff/scripts/handoff_extract.py'


def find_transcript(arg):
    if arg and os.path.isfile(arg):
        return Path(arg)
    sid = arg or os.environ.get('CLAUDE_CODE_SESSION_ID') or os.environ.get('CODEX_SESSION_ID')
    if sid:
        hits = glob.glob(str(CLAUDE / '*' / f'{sid}*.jsonl')) + glob.glob(str(CODEX / '**' / f'rollout-*{sid}*.jsonl'), recursive=True)
        if hits:
            return Path(max(hits, key=os.path.getmtime))
        sys.exit(f'no transcript for session {sid}')
    folder = CLAUDE / re.sub(r'[^A-Za-z0-9]', '-', os.getcwd())
    hits = glob.glob(str(folder / '*.jsonl'))
    if not hits:
        sys.exit('no session given and no Claude transcript for this folder')
    return Path(max(hits, key=os.path.getmtime))


def local(ts):
    """Transcripts store UTC; show the user's local time."""
    try:
        return dt.datetime.fromisoformat(ts.replace('Z', '+00:00')).astimezone().strftime('%Y-%m-%d %H:%M')
    except ValueError:
        return ts[:16]


def strip(text):
    if isinstance(text, list):  # a message with an image or other non-text part
        text = '\n'.join(p.get('text', '') if isinstance(p, dict) else str(p) for p in text)
    text = re.sub(r'<system-reminder>.*?</system-reminder>', '', text, flags=re.S)
    return text.strip()


def events(path):
    """Yield (timestamp, kind, payload): kind is user, assistant, tool, or compact."""
    for line in open(path, errors='ignore'):
        try:
            j = json.loads(line)
        except ValueError:
            continue
        ts = local(j.get('timestamp') or '')
        att = j.get('attachment') if j.get('type') == 'attachment' else None
        if att and att.get('type') == 'queued_command' and (att.get('origin') or {}).get('kind') == 'human':
            yield ts, 'user', att.get('prompt') or ''   # typed while the assistant was working
            continue
        if j.get('type') in ('user', 'assistant') and 'message' in j:  # Claude Code
            if j.get('isMeta') or j.get('isSidechain'):
                continue
            content = j['message'].get('content')
            items = [{'type': 'text', 'text': content}] if isinstance(content, str) else (content or [])
            for x in items:
                if not isinstance(x, dict):
                    continue
                if x.get('type') == 'text':
                    yield ts, j['type'], x.get('text', '')
                elif x.get('type') == 'tool_use':
                    yield ts, 'tool', (x.get('name'), x.get('input') or {})
        elif j.get('type') == 'response_item':  # Codex
            p = j.get('payload', {})
            if p.get('type') == 'message' and p.get('role') in ('user', 'assistant'):
                for x in p.get('content') or []:
                    if x.get('type') in ('input_text', 'output_text'):
                        yield ts, p['role'], x.get('text', '')
            elif p.get('type') == 'custom_tool_call':
                yield ts, 'tool', ('Bash', {'command': p.get('input') or ''})
            elif p.get('type') == 'function_call':
                try:
                    args = json.loads(p.get('arguments') or '{}')
                except ValueError:
                    args = {}
                if p.get('name') == 'spawn_agent':  # Codex Desktop subagent
                    yield ts, 'tool', ('Agent', {'description': args.get('task_name') or '',
                                                 'subagent_type': args.get('model') or 'parent model'})
                    continue
                cmd = args.get('cmd') or args.get('command')
                yield ts, 'tool', ('Bash', {'command': ' '.join(cmd) if isinstance(cmd, list) else cmd or ''})


def user_turns(path):
    out = []
    for ts, kind, x in events(path):
        if kind != 'user':
            continue
        t = strip(x)
        if not t:
            continue
        if t.startswith(COMPACT):
            out.append((ts, '(context compacted here; the summary is in the transcript)'))
            continue
        if t.startswith(NOISE):
            m = re.search(r'<command-name>(.*?)</command-name>.*?<command-args>(.*?)</command-args>', t, re.S)
            if m and m.group(1).strip() not in ('/model', '/clear', '/compact', '/cost', '/context'):
                out.append((ts, f'{m.group(1).strip()} {m.group(2).strip()}'.strip()))
            continue
        t = re.sub(r'<pasted_content[^>]*>(.*?)</pasted_content[^>]*>',
                   lambda m: f'[pasted text, {len(m.group(1))} characters: «{m.group(1).strip()[:300]}…»]', t, flags=re.S)
        if out and t[:200] == out[-1][1][:200] or any(t[:200] == o[1][:200] for o in out[-3:]):
            continue   # a queued message is also delivered as an ordinary one
        if len(t) > LONG:
            t = t[:LONG] + f' … [{len(t) - LONG} more characters at {ts}]'
        out.append((ts, t))
    return out


def activity(path):
    files, commits, agents, skills = {}, [], [], []
    for ts, kind, x in events(path):
        if kind != 'tool':
            continue
        name, inp = x
        if name in ('Write', 'Edit', 'MultiEdit', 'NotebookEdit'):
            p = inp.get('file_path') or inp.get('notebook_path') or ''
            files[p] = files.get(p, 0) + 1
        elif name == 'Bash':
            cmd = inp.get('command') or ''
            if re.search(r'(^|[;&|(\'"`]\s*)git (-C \S+ )?commit', cmd, re.M):
                m = (re.search(r'-\w*m\s+\\?["\']([^"\'\\\n]+)', cmd)
                     or re.search(r'-\w*m\s+"\$\(cat <<\s*["\']?EOF["\']?\n([^\n]+)', cmd))
                commits.append((ts, m.group(1) if m else cmd[:120]))
            for m in re.finditer(r'\*\*\* (?:Add|Update) File: ([^\s\\"\']+)', cmd if 'apply_patch' in cmd else ''):
                files[m.group(1)] = files.get(m.group(1), 0) + 1
        elif name in ('Agent', 'Task'):
            agents.append((ts, inp.get('description') or inp.get('name') or '', inp.get('subagent_type') or ''))
        elif name == 'Skill':
            skills.append(inp.get('skill', ''))
    return files, commits, agents, skills


def around(path, at, context):
    rows = [(ts, kind, x) for ts, kind, x in events(path) if kind in ('user', 'assistant') and strip(x)
            and not strip(x).startswith(NOISE)]
    if not rows:
        sys.exit('empty transcript')
    at = at.replace('T', ' ')[:16]
    i = next((k for k, r in enumerate(rows) if r[0] >= at), len(rows) - 1)
    users = [k for k, r in enumerate(rows) if r[1] == 'user']
    before = [k for k in users if k <= i][-context:] or users[:1]
    start = before[0]
    after = [k for k in users if k > i][:context + 1]
    end = after[-1] if len(after) > context else len(rows)
    for ts, kind, x in rows[start:end]:
        label = 'USER' if kind == 'user' else 'ASSISTANT'
        text = strip(x)
        if text.startswith(COMPACT):
            text = '(context compacted here; summary omitted)'
        elif len(text) > 4000:
            text = text[:4000] + f' … [{len(text) - 4000} more characters]'
        print(f'--- {label} {ts}\n{text}\n')


def pasted(turns):
    """Files the user pasted: Codex keeps only a path under ~/.codex/attachments in the message."""
    seen = []
    for _, t in turns:
        for m in re.finditer(r'^## ".*": (/.+)$', t, re.M):
            if m.group(1) not in seen:
                seen.append(m.group(1))
    return seen


def grouped(agents):
    """Past twenty agents, one line per task family (digits folded) instead of one per agent."""
    if len(agents) <= 20:
        return [f'{ts} {d}' + (f' ({t})' if t else '') for ts, d, t in agents]
    families = {}
    for ts, d, t in agents:
        families.setdefault((re.sub(r'\d+', '#', d), t), []).append(ts)
    return [f'{len(v)} × {d}' + (f' ({t})' if t else '') + f', {v[0]} to {v[-1]}'
            for (d, t), v in sorted(families.items(), key=lambda kv: -len(kv[1]))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', nargs='?')
    ap.add_argument('--at', help='local time such as "2026-11-04 21:20" (as printed in the record) to show the exchange around')
    ap.add_argument('--context', type=int, default=2, help='user turns before and after --at (default 2)')
    ap.add_argument('--pasted', metavar='DIR', help='copy the files the user pasted into DIR (next to the handoff)')
    a = ap.parse_args()
    path = find_transcript(a.session)
    if a.at:
        return around(path, a.at, a.context)
    turns = user_turns(path)
    files, commits, agents, skills = activity(path)
    m = re.search(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', path.stem)
    sid = m.group(0) if m else path.stem
    first = turns[0][0] if turns else ''
    last = turns[-1][0] if turns else ''
    print(f'# Session record\n\nTranscript: {path}\nSession: {sid}\nFrom {first} to {last} (local time); {len(turns)} user messages, '
          'including those typed while the assistant was working.')
    print(f'Look up a moment with: python3 {INSTALLED} {sid} --at "<local time>"\n')
    print('## The user\'s messages, verbatim\n')
    for ts, t in turns:
        print(f'- **{ts}** {t}')
    if files:
        print('\n## Files written or edited\n')
        for p, n in sorted(files.items(), key=lambda kv: -kv[1]):
            print(f'- {p} ({n})')
    if commits:
        print('\n## Commits\n')
        for ts, m in commits:
            print(f'- {ts} {m}')
    if agents:
        print('\n## Agents started\n')
        for line in grouped(agents):
            print(f'- {line}')
    files_pasted = pasted(turns)
    if files_pasted:
        print('\n## Files the user pasted\n')
        for n, src in enumerate(files_pasted, 1):
            note = 'no longer on disk' if not os.path.isfile(src) else 'not copied; rerun with --pasted DIR'
            if a.pasted and os.path.isfile(src):
                os.makedirs(a.pasted, exist_ok=True)
                note = 'copied to ' + shutil.copy2(src, os.path.join(a.pasted, f'pasted-{n:02d}{Path(src).suffix}'))
            print(f'- {src} ({note})')
    if skills:
        print('\n## Skills used\n\n' + ', '.join(sorted(set(skills))))


if __name__ == '__main__':
    main()
