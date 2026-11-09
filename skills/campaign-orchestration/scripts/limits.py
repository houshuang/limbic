#!/usr/bin/env python3
"""The lanes' shared disk and memory limit, read from one file on every call.

Job scripts: `python3 limits.py check` (exit 0 = room, 1 = no room, 2 = file unreadable), or
`from limits import room`. launch.sh uses `limits.py quote` to tell workers the current numbers.
"""
import json, os, shutil, subprocess, sys

LIMITS = os.environ.get('LANE_LIMITS_FILE', '/Users/stian/src/skard-state/limits.json')


def load():
    with open(LIMITS) as f:
        return json.load(f)


def room(limits=None):
    """Return (has_room, reason) from free disk on / and the kernel's memory pressure level."""
    lim = limits or load()
    free = shutil.disk_usage('/').free // 2**30
    level = int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True))
    ok = free >= lim['disk_free_gib'] and level <= lim['memory_pressure_max']
    return ok, '%d GiB free (need %d), memory pressure %d (max %d)' % (free, lim['disk_free_gib'], level, lim['memory_pressure_max'])


def quote(lim):
    return ('At least %d GiB free disk and memory pressure level %d or lower (kern.memorystatus_vm_pressure_level). '
            'Gate on `python3 %s check`, which reads %s on every call; never copy these numbers into a script or brief, '
            'and do not gate on free swap.' % (lim['disk_free_gib'], lim['memory_pressure_max'], os.path.abspath(__file__), LIMITS))


if __name__ == '__main__':
    try:
        if sys.argv[1:] == ['quote']:
            print(quote(load()))
        else:
            ok, why = room()
            print(('room: ' if ok else 'no room: ') + why)
            sys.exit(0 if ok else 1)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
        print('limits unreadable: %s' % e)
        sys.exit(2)
