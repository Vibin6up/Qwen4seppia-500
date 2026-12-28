"""Synthetic timing replay checks."""
import json
import unittest
from sm86_timing import timeline, pairs, LONG, SHORT


class Timing(unittest.TestCase):
    def setUp(self):
        self.events = [
            'lat admit id=9 slot=5 start=130544 enter=1 target=6 post=20 suffix=22 ring=24 done=27',
            'lat part id=9 slot=5 count=14 begin=30 end=37 save=0',
            'lat finish id=9 at=40 final=1',
            'lat token id=9 us=47',
        ]

    def test_sum(self):
        result, = timeline(self.events)
        self.assertEqual(result.pop('total'),47)
        self.assertEqual(result.pop('tail'),14)
        self.assertEqual(result.pop('prompt'),130558)
        self.assertEqual(result['forward'],7)
        self.assertEqual(result['restore'],14)
        self.assertEqual(sum(result.values()),47)

    def test_bad_timeline(self):
        for events in (self.events[:-1], self.events[:1]+self.events[2:],
                       [s.replace('end=37','end=29') for s in self.events],
                       [s.replace('final=1','final=0') for s in self.events]):
            with self.assertRaises(ValueError):
                timeline(events)

    def test_paired(self):
        rows=[json.dumps(dict(task=k,rows=[dict(i=i,ok=True,prompt_sha='x',
                         expected_sha='y',prompt=60,answer_sha='a') for i in range(8)]))
              for k in (*SHORT,*LONG)]
        self.assertEqual(pairs(rows,rows),{})
        other=rows.copy()
        item=json.loads(other[0])
        item['rows'][2].update(ok=False,answer_sha='b')
        other[0]=json.dumps(item)
        self.assertEqual(pairs(rows,other),dict(new_failures=1,tool=1))
        item['rows'][2].update(prompt_sha='wrong')
        other[0]=json.dumps(item)
        with self.assertRaises(ValueError):
            pairs(rows,other)
