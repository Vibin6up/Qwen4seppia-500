import unittest
from sm86_routes import report


class Routes(unittest.TestCase):
    def test_counts(self):
        batch=[f'routes176 1 {i} 16 8 95 55' for i in range(40)]
        solo=[f'routes176 5 {i} 1 1 8 8' for i in range(40)]
        out=report(batch+solo)
        self.assertEqual(out['eight'],dict(steps=1,assignments=5120,summed_worker_unique=3800,batch_unique=2200))
        self.assertEqual(out['all']['batch_unique'],2520)
        for bad in [batch[:-1],batch+batch,batch[::-1],['routes176 1 0 16 8 90 91']]:
            with self.assertRaises(ValueError):
                report(bad)
