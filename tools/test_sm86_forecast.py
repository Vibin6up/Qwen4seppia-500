import unittest

from sm86_forecast import propose, report
from test_sm86_pages import synthetic


class Forecast(unittest.TestCase):
    def test_prior_only(self):
        past=[{3,9},{1,3,9},{9,3,5},{1,3,7,9}]
        sets=propose(past,{9},1)
        self.assertEqual(sets['all3'],{3})
        self.assertEqual(sets['votes'],{3})
        for prediction in sets.values():
            self.assertTrue(prediction<=({1,3,7}))
            self.assertLessEqual(len(prediction),1)
        self.assertFalse(propose(past[:2],set(),128)['all3'])

    def test_reset(self):
        counts=report(synthetic())['counts']
        self.assertEqual(counts['previous']['demand'],9)
        self.assertEqual(counts['previous']['hits'],9)
        self.assertEqual(counts['all3']['hits'],7)
        self.assertEqual(counts['all3']['remaining'],2)
        with self.assertRaises(ValueError):
            report([next(synthetic())])
        with self.assertRaises(ValueError):
            report(synthetic(),129)
