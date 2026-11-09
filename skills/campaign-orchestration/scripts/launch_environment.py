"""Prepare the shared launch environment before consuming any lane state."""
import os
from pathlib import Path
import shlex
import shutil
import socket
import sys
import time

def budget_refusal(lane, engine, env=None):
    """One-line reason when the engine is held by budget, else None.

    The verdict is budget.gate, the same call the keeper makes, so the launcher and the keeper never disagree
    (a disagreement burns the keeper's fresh-session counter). Where no usage data can be read (alif) the keeper's
    mirrored HOLD-<engine> file decides. ALLOW_OVER_BUDGET=1 overrides and is recorded in the lane folder.
    """
    env = os.environ if env is None else env
    if env.get('LANE_SESSION_GUARDED'):   # the guard re-runs launch.sh after this check already passed
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import budget
    if engine not in budget.ENGINES:
        return None
    hold = budget.HOLD_DIR / f'HOLD-{engine}'
    if budget.POLICY.exists():
        ok, reason, info = budget.gate(engine, budget.load())
        if ok and info.get('used') is None and hold.exists():
            ok, reason = False, hold.read_text().strip() or f'{engine} held'
    elif hold.exists():
        ok, reason = False, hold.read_text().strip() or f'{engine} held'
    else:
        return None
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
    # claude refuses bypassPermissions as root without IS_SANDBOX. One export here reaches launch.sh, resume.sh and
    # drive-loop drivers alike: on 9 Nov the keeper's automatic resume of a Claude lane on alif exited 1 without it.
    if os.geteuid() == 0:
        exports['IS_SANDBOX'] = '1'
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
