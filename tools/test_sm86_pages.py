import unittest

import sm86_pages as p


def synthetic():
    for step in range(2):
        for layer in range(p.LAYERS):
            a=f'cache131 {layer} {step+1} {1-step} 0 0 1 0 100 1 {p.SLOTS} {step-1} 0 6'
            yield (a+' -1 -1 0'*(p.SLOTS-1)+'\n').encode()


class Pages(unittest.TestCase):
    def test_basic(self):
        result=p.report(synthetic())
        self.assertEqual(result['observed']['segments'],1)
        self.assertEqual(result['observed']['misses'],10)
        self.assertEqual(result['observed']['int8_bytes'],10*16*1088)
        self.assertEqual(result['observed']['whole_bytes'],2048*16)
        self.assertEqual(result['observed']['ideal_128_per_next_layer'],9*16*1088)
        self.assertEqual(result['lru_reference']['later'],0)
        self.assertEqual(result['lru_shared']['256']['total'],2048*16)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            p.report([next(synthetic())])

    def test_missing_misses(self):
        lines=list(synthetic())
        lines[0]=lines[0].replace(b'0 1 1 ',b'0 1 0 ',1)
        with self.assertRaisesRegex(ValueError,'accounting'):
            p.report(lines)

    def test_capacity(self):
        with self.assertRaisesRegex(ValueError,'capacity'):
            p.resident([],2048,True,1500)

    def test_equal_budget(self):
        steps=[(True,[(set(),set(range(n))) for n in [9,1,5,4]])]
        self.assertEqual(p.schedule(steps,3),dict(demand=19,single=7,double=9,extra=2))
        self.assertEqual(p.schedule(steps*2,3)['extra'],4)
        with self.assertRaises(ValueError):
            p.schedule(steps,0)
