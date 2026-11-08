"""Prepare the shared launch environment before consuming any lane state."""
import os
from pathlib import Path
import shlex
import shutil
import socket
import sys
import time

MARGIN = 2.0   # percentage points under the pacing line at which a launch is already refused


def budget_refusal(lane, engine, env=None):
    """One-line reason when the engine's weekly window is at its line, else None.

    Uses budget.gate (what the keeper uses) plus the keeper's hold file, which is the only source on a machine
    that cannot read the usage logs (alif). No policy file means no budget is configured. ALLOW_OVER_BUDGET=1
    overrides and is recorded in the lane folder.
    """
    env = os.environ if env is None else env
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import budget
    if not budget.POLICY.exists() or engine not in budget.ENGINES:
        return None
    P = budget.load()
    ok, reason, info = budget.gate(engine, P)
    margin = float(env.get('LAUNCH_BUDGET_MARGIN', MARGIN))
    if ok and info.get('used') is not None and info['used'] > info['line'] - margin:
        ok, reason = False, f'{reason}; within {margin:g} points of the line'
    hold = budget.HOLD_DIR / f'HOLD-{engine}'
    if ok and hold.exists():
        ok, reason = False, hold.read_text().strip() or f'{engine} held'
    if ok:
        return None
    if env.get('ALLOW_OVER_BUDGET') == '1':
        Path(lane).mkdir(parents=True, exist_ok=True)
        with open(Path(lane) / 'budget-override.log', 'a') as f:
            f.write(f'{time.strftime("%F %T")} launched over budget (ALLOW_OVER_BUDGET=1): {reason}\n')
        return None
    return f'{reason}; no launch (ALLOW_OVER_BUDGET=1 overrides)'


def environment(lane, engine=None, *, path=None):
    exports = {}
    # Both the keeper service and manual ssh launches must use alif's login.
    if socket.gethostname().split('.')[0].startswith('alif') or str(Path(lane).absolute()).startswith(('/srv/agents/skard/', '/srv/media/agents/skard/')):
        exports['CODEX_HOME'] = '/opt/alif/.codex'
    if engine:
        executable = shutil.which(engine, path=path)
        if not executable:
            raise ValueError(engine + ' is not executable on PATH; no launch state consumed')
        # Codex's npm entry point uses /usr/bin/env node. An absolute CLI path
        # alone does not repair a non-login shell's missing Node PATH.
        with open(executable, 'rb') as stream:
            header = stream.readline(256)
        if b'/usr/bin/env node' in header and not shutil.which('node', path=path):
            raise ValueError('node is not executable on PATH for ' + executable)
        exports['LANE_EXECUTABLE'] = str(Path(executable).absolute())
    return exports


if __name__ == '__main__':
    try:
        if len(sys.argv) > 2:
            refusal = budget_refusal(sys.argv[1], sys.argv[2])
            if refusal:
                raise ValueError(refusal)
        for key, value in environment(*sys.argv[1:]).items():
            print('export ' + key + '=' + shlex.quote(value))
    except (OSError, ValueError) as error:
        print('refused: ' + str(error), file=sys.stderr)
        raise SystemExit(2)
