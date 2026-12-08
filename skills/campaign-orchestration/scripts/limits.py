#!/usr/bin/env python3
"""The lanes' shared disk and memory limit, read from one file on every call.

Job scripts: `python3 limits.py check` (exit 0 = room, 1 = no room, 2 = file unreadable), or
`from limits import room`. launch.sh uses `limits.py quote` to tell workers the current numbers.
"""
import json, os, shlex, shutil, subprocess, sys

LIMITS = os.environ.get('LANE_LIMITS_FILE', '/Users/stian/src/skard-state/limits.json')


def load(path=None):
    with open(path or LIMITS) as f:
        return json.load(f)


def required_gib(lim, tier='default'):
    if tier == 'lane' and 'lane_disk_free_gib' in lim:
        return lim['lane_disk_free_gib']
    return lim['disk_free_gib']


def room(limits=None, tier='default', path=None):
    """Return (has_room, reason) from free disk on / and the kernel's memory pressure level."""
    lim = limits if limits is not None else load(path)
    need = required_gib(lim, tier)
    free = shutil.disk_usage('/').free // 2**30
    level = int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True))
    ok = free >= need and level <= lim['memory_pressure_max']
    return ok, '%d GiB free (need %d), memory pressure %d (max %d)' % (free, need, level, lim['memory_pressure_max'])


def quote(lim, tier='default', path=None):
    need = required_gib(lim, tier)
    args = ['python3', os.path.abspath(__file__), 'check']
    if tier == 'lane':
        args += ['--tier', 'lane']
    if path:
        args += ['--file', path]
    return ('At least %d GiB free disk and memory pressure level %d or lower (kern.memorystatus_vm_pressure_level). '
            'Gate on `%s`, which reads %s on every call; never copy these numbers into a script or brief, '
            'and do not gate on free swap.' % (need, lim['memory_pressure_max'], shlex.join(args), path or LIMITS))


def worker_quote(repo):
    config = os.path.join(repo, '.coordinator.json')
    if os.path.isfile(config):
        with open(config) as f:
            capacity = json.load(f).get('capacity') or {}
        if capacity.get('limits_tier') == 'lane':
            path = capacity.get('limits_file')
            if path and not os.path.isabs(path):
                path = os.path.abspath(os.path.join(repo, path))
            policy = load(path)
            return ('Lightweight lane work: ' + quote(policy, 'lane', path)
                    + ' Heavy readers and exports: ' + quote(policy, 'default', path))
    return quote(load())


if __name__ == '__main__':
    try:
        args = sys.argv[1:]
        if args[:1] == ['worker-quote'] and len(args) == 2:
            print(worker_quote(args[1]))
            sys.exit(0)
        tier = 'default'
        path = None
        cmd = 'check'
        i = 0
        while i < len(args):
            if args[i] in ('check', 'quote'):
                cmd = args[i]; i += 1
            elif args[i] == '--tier' and i + 1 < len(args):
                tier = args[i + 1]; i += 2
            elif args[i] == '--file' and i + 1 < len(args):
                path = args[i + 1]; i += 2
            else:
                i += 1
        if cmd == 'quote':
            print(quote(load(path), tier=tier, path=path))
        else:
            ok, why = room(tier=tier, path=path)
            print(('room: ' if ok else 'no room: ') + why)
            sys.exit(0 if ok else 1)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
        print('limits unreadable: %s' % e)
        sys.exit(2)
