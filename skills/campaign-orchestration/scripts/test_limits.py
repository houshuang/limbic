import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import limits

REAL = '/Users/stian/src/skard-state/limits.json'


def run(*args, file=REAL):
    return subprocess.run(['/usr/bin/python3', os.path.join(HERE, 'limits.py'), *args], capture_output=True, text=True,
                          env=dict(os.environ, LANE_LIMITS_FILE=file))


class LimitsTest(unittest.TestCase):
    def test_real_sysctl_output_parses(self):
        ok, why = limits.room({'disk_free_gib': 0, 'memory_pressure_max': 4})
        self.assertTrue(ok, why)

    def test_quoted_check_uses_the_same_tier(self):
        policy = dict(disk_free_gib=30, lane_disk_free_gib=15, memory_pressure_max=2)
        self.assertIn('check --tier lane', limits.quote(policy, tier='lane'))
        self.assertNotIn('--tier lane', limits.quote(policy))

    def test_file_is_read_on_every_call(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'limits.json')
            open(p, 'w').write(json.dumps({'disk_free_gib': 0, 'memory_pressure_max': 4}))
            self.assertEqual(run('check', file=p).returncode, 0)
            open(p, 'w').write(json.dumps({'disk_free_gib': 10**6, 'memory_pressure_max': 4}))
            self.assertEqual(run('check', file=p).returncode, 1)
            open(p, 'w').write('not json')
            self.assertEqual(run('check', file=p).returncode, 2)
            open(p, 'w').write('{"disk_free_gib": "30", "memory_pressure_max": 1}')
            self.assertEqual(run('check', file=p).returncode, 2)

    @unittest.skipUnless(os.path.exists(REAL), 'no real limits file')
    def test_real_file_is_quoted(self):
        lim = json.load(open(REAL))
        self.assertIn('%d GiB' % lim['disk_free_gib'], run('quote').stdout)


if __name__ == '__main__':
    unittest.main()
