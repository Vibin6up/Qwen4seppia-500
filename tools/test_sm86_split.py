import unittest

from sm86_split import report

D='dispatch161 8 14 16 1 1'
S='split161 8 14 400 10 3 2 4 1 1 0.1 0.5'


class Trace(unittest.TestCase):
    def test_counts(self):
        a=report([D,S,'dispatch161 4 7 8 1 0','dispatch161 2 6 8 0 1'])
        b=a['bounded']
        self.assertEqual((b['steps'],b['samples'],b['rows'],b['verify_buckets'],b['spec_steps']),(2,1,21,24,1))
        self.assertEqual(b['mean_ms']['qsa'],3)
        self.assertEqual(b['mean_ms']['copy_wait_consume'],.1)
        self.assertNotIn('mean_ms',a['ordinary'])

    def test_direct(self):
        b=report([D,S,'dispatch161 8 8 0 1 1'])['bounded']
        self.assertEqual(b['direct_steps'],1)

    def test_reject(self):
        for rows in ([],[S],[D],[D,S,S],[D,S+' 0'],[D,S.replace('14','12')],
                     [D,S.replace('0.1','nan')],[D.replace('14','17'),S]):
            with self.assertRaises(ValueError):
                report(rows)

    def test_warm(self):
        from sm86_split import warm_only
        end='chat id=fake prompt=3453 completion=24 finish=stop'
        rows=[D,S]+[end]*33+[D,S,D]+[end]*32
        self.assertEqual(warm_only(rows)['warm']['steps'],2)
        for data in [rows[0:-1],rows+[D]]:
            with self.assertRaises(ValueError):
                warm_only(data)
