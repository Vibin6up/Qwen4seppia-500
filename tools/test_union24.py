import unittest
from union24_summary import summarize

STEP="restored decode active=8 rows=24 spec=1 graph=0 tree=0\n"
PROOF="union24 rows=24 united=10 launches=10 peak_bound=8224"


class UnionTest(unittest.TestCase):
    def test_admit(self):
        self.assertEqual(summarize(STEP+PROOF)['united'],10)

    def test_fallback(self):
        r=summarize(STEP+"union24 rows=24 united=7 launches=13 peak_bound=8225")
        self.assertEqual(r['split'],3)

    def test_reject(self):
        for record in [STEP, PROOF, STEP+STEP, STEP.replace('active=8','active=7')+PROOF,
                       STEP+PROOF.replace('8224','8225'),STEP+PROOF.replace('launches=10','launches=11')]:
            with self.assertRaises(ValueError):
                summarize(record)
