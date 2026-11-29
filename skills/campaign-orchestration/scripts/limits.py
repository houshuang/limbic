#!/usr/bin/env python3
"""The lanes' shared disk and memory limit, read from one file on every call.

Job scripts: `python3 limits.py check` (exit 0 = room, 1 = no room, 2 = file unreadable), or
`from limits import room`. launch.sh uses `limits.py quote` to tell workers the current numbers.
"""
import json, os, shutil, subprocess, sys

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


def quote(lim, tier='default'):
    need = required_gib(lim, tier)
    return ('At least %d GiB free disk and memory pressure level %d or lower (kern.memorystatus_vm_pressure_level). '
            'Gate on `python3 %s check`, which reads %s on every call; never copy these numbers into a script or brief, '
            'and do not gate on free swap.' % (need, lim['memory_pressure_max'], os.path.abspath(__file__), LIMITS))


if __name__ == '__main__':
    try:
        args = sys.argv[1:]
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
            print(quote(load(path), tier=tier))
        else:
            ok, why = room(tier=tier, path=path)
            print(('room: ' if ok else 'no room: ') + why)
            sys.exit(0 if ok else 1)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
        print('limits unreadable: %s' % e)
        sys.exit(2)
