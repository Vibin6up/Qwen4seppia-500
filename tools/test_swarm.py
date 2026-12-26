"""Offline checks only. No model, CUDA, network or generated code execution."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import swarm
import swarm_bench as bench
import swarm_results as results

ROOT = Path(__file__).resolve().parents[1]


class Swarm(unittest.TestCase):
    def test_profiles(self):
        flags, env = swarm.history_command()
        self.assertEqual(env['S500_EXTRA_CHECKPOINT'], '1')
        for args, ctx, host, kv in [(flags, '262144', '20GiB', 'kv=fp8'),
                                    (swarm.command(), '131072', '6GiB', 'kv=int8')]:
            self.assertEqual(args[args.index('--ctx') + 1], ctx)
            self.assertEqual(args[args.index('--kv-host-budget') + 1], host)
            self.assertIn(kv, args[args.index('--quant') + 1])
            self.assertEqual(args[-4:], ['--host', '127.0.0.1', '--port', '18781'])
            self.assertEqual(args[args.index('--vision') + 1], 'off')
        self.assertNotIn('--multi-slot-spec', flags)
        short = swarm.command()
        self.assertEqual(short[short.index('--max-batch') + 1], '8')
        self.assertEqual(short[short.index('--multi-slot-spec') + 1], 'on')
        self.assertEqual(len(swarm.INPUTS), 4)
        self.assertTrue(set(swarm.INPUTS) <= swarm.assets.FILES.keys())
        with patch.object(swarm.subprocess, 'check_output', return_value='other, 24000, 310'):
            with self.assertRaises(RuntimeError):
                swarm.check_host('requested')

    def test_public_totals(self):
        source = ROOT / 'results/swarm.csv'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         '0cefa8c8e60b1e9074fe422214fef422338aa2c4aff7c3d3420a020c17102994')
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 80)
        for run in ['87b', '88b', '89d', '90b', '91b']:
            for n in (1, 2, 4, 8):
                sub = {r['task']: r for r in rows if r['run'] == run and int(r['clients']) == n}
                total = sub.pop('all')
                self.assertEqual(set(sub), {'tool', 'edit', 'code'})
                self.assertEqual(int(total['requests']), 48)
                for field in ('requests', 'passed', 'output_tokens', 'seconds', 'lost_vs_solo',
                              'gained_vs_solo', 'capped', 'foreign'):
                    self.assertAlmostEqual(sum(float(r[field]) for r in sub.values()), float(total[field]))
                for r in [total, *sub.values()]:
                    self.assertEqual(int(r['foreign']), 0)
                    self.assertAlmostEqual(float(r['aggregate_tps']),
                                           int(r['output_tokens']) / float(r['seconds']), delta=0.00501)
                if run == '87b':
                    self.assertEqual(total['passed'], '43')
                    self.assertEqual(total['capped'], '0')
                    self.assertIn(f"{float(total['aggregate_tps']):,.2f}", (ROOT / 'README.md').read_text())

    def test_offline_stream(self):
        schedule = [('tool', 1, 100, 1), *bench.schedule()]
        samples = [bench.task(k, i) for k, _, o, m in schedule for i in range(o, o + m)]
        self.assertEqual(len(samples), 193)
        # Pinned from the original matched workload, including its one warmup.
        self.assertEqual(hashlib.sha256(json.dumps(samples).encode()).hexdigest(),
                         'b363705c6de70a0dd708e42cea1fbd1f3a8a7392df9e49dff9861f564a3c62f8')
        lookup = {q: value for q, value, key in samples}

        def respond(request, timeout):
            if request == bench.url + 'models':
                return io.BytesIO(json.dumps({'data': [{'id': bench.MODEL}]}).encode())
            self.assertEqual(request.full_url, bench.url + 'chat/completions')
            body = json.loads(request.data)
            value = lookup[body['messages'][0]['content']]
            # Intentionally fail code tasks to verify that failure time counts.
            answer = value if isinstance(value, str) else json.dumps(value)
            event = {'choices': [{'delta': {'content': answer}, 'finish_reason': 'stop'}],
                     'usage': {'completion_tokens': 12}}
            return io.BytesIO(b'data: ' + json.dumps(event).encode() + b'\n' + b'data: [DONE]\n')

        with tempfile.TemporaryDirectory() as folder, patch.object(results, 'RUNS', Path(folder)), \
                patch.object(bench.local, 'open', respond), patch.object(bench.time, 'sleep') as sleep:
            bench.run(Path(folder) / 'test')
            self.assertEqual(sleep.call_count, 8)
            with self.assertRaises(FileExistsError):
                bench.run(Path(folder) / 'test')
            output = io.StringIO()
            results.summarize('test', output)
            rows = list(csv.DictReader(io.StringIO(output.getvalue())))
            self.assertEqual(len(rows), 16)
            self.assertEqual([r['passed'] for r in rows if r['task'] == 'all'], ['32'] * 4)
            self.assertTrue(all(float(r['passing_tps']) == 0 for r in rows if r['task'] == 'code'))


if __name__ == '__main__':
    unittest.main()
