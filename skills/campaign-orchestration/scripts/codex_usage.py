#!/usr/bin/env python3
"""Token use of one Codex thread's subagents, by task family, model and effort. Spends no tokens.

A Codex Desktop orchestrator spawns subagents with `spawn_agent`; each writes its own rollout under
$CODEX_HOME/sessions with the parent thread id in its first line. The parent sees only final answers,
so nobody sees what a family of tasks cost or which model ran it. This reads the rollouts and says.

    codex_usage.py THREAD_ID            # table by task family (digits in task names folded to #)
    codex_usage.py THREAD_ID --json
    codex_usage.py THREAD_ID --require-model   # exit 1 if any subagent ran on the parent's model

Measured (Hamar sweep, 11-14 Dec 2026): 343 subagents, 3.4 billion input tokens, every one on the
parent's model at its highest effort, because no spawn call named a model.
"""
import glob, json, os, re, sys
from collections import defaultdict
from pathlib import Path

CODEX_HOME = Path(os.environ.get('CODEX_HOME', Path.home() / '.codex'))


def read(path):
    """(meta, models seen, last model, effort, usage, tool calls) for one rollout."""
    meta, models, model, effort, usage, calls = {}, set(), None, None, {}, 0
    with open(path, errors='ignore') as f:
        for line in f:
            if '"session_meta"' in line[:200]:
                meta = meta or json.loads(line).get('payload', {})  # a resumed session repeats it without the task
            elif '"turn_context"' in line[:200]:
                p = json.loads(line).get('payload', {})
                model, effort = p.get('model') or model, p.get('effort') or p.get('reasoning_effort') or effort
                models.add(model)
            elif '"token_count"' in line:
                info = (json.loads(line).get('payload') or {}).get('info')
                if info:
                    usage = info.get('total_token_usage') or usage
            elif '"function_call"' in line or '"custom_tool_call"' in line:
                calls += 1
    return meta, models, model, effort, usage, calls


def spawn(first_line):
    try:
        source = json.loads(first_line).get('payload', {}).get('source')
    except ValueError:
        return {}
    return (source.get('subagent') or {}).get('thread_spawn') or {} if isinstance(source, dict) else {}


def collect(thread):
    files = sorted(glob.glob(str(CODEX_HOME / 'sessions' / '**' / 'rollout-*.jsonl'), recursive=True))
    parent = next((f for f in files if thread in os.path.basename(f)), None)
    if not parent:
        sys.exit(f'No rollout for thread {thread} under {CODEX_HOME}/sessions')
    parent_models = read(parent)[1]
    rows = []
    for f in files[files.index(parent):]:
        with open(f, errors='ignore') as handle:
            first = handle.readline()
        if thread not in first or spawn(first).get('parent_thread_id') != thread:
            continue
        meta, _, model, effort, usage, calls = read(f)
        name = (meta.get('agent_path') or '').rsplit('/', 1)[-1] or '?'
        rows.append(dict(task=name, family=re.sub(r'\d+', '#', name), model=model, effort=effort,
                         input=usage.get('input_tokens', 0),
                         uncached=usage.get('input_tokens', 0) - usage.get('cached_input_tokens', 0),
                         output=usage.get('output_tokens', 0), calls=calls))
    return parent_models, rows


def table(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['family'], r['model'], r['effort']].append(r)
    out = []
    for (family, model, effort), g in groups.items():
        total = sum(r['input'] for r in g)
        out.append(dict(family=family, model=model, effort=effort, agents=len(g), input=total,
                        input_per_agent=total // len(g), uncached=sum(r['uncached'] for r in g),
                        output=sum(r['output'] for r in g), calls_per_agent=sum(r['calls'] for r in g) // len(g)))
    return sorted(out, key=lambda r: -r['input'])


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 1:
        sys.exit(__doc__)
    parent_models, rows = collect(args[0])
    summary = table(rows)
    inherited = sum(r['model'] in parent_models for r in rows)
    parent_model = ', '.join(sorted(m for m in parent_models if m))
    if '--json' in argv:
        print(json.dumps(dict(parent_model=parent_model, agents=len(rows), inherited=inherited, families=summary), indent=1))
    else:
        print(f'{len(rows)} subagents, {sum(r["input"] for r in rows) / 1e6:,.0f}M input tokens; '
              f'{inherited} ran on the parent model {parent_model}')
        print(f'{"family":24}{"model":16}{"effort":8}{"n":>4}{"input M":>10}{"per agent M":>13}{"uncached M":>12}{"out k":>8}{"calls/agent":>13}')
        for r in summary:
            print(f'{r["family"][:23]:24}{str(r["model"])[:15]:16}{str(r["effort"])[:7]:8}{r["agents"]:>4}'
                  f'{r["input"] / 1e6:>10,.0f}{r["input_per_agent"] / 1e6:>13,.1f}{r["uncached"] / 1e6:>12,.1f}'
                  f'{r["output"] / 1e3:>8,.0f}{r["calls_per_agent"]:>13}')
    if '--require-model' in argv and inherited:
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1:])
