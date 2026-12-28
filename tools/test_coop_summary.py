import unittest
from coop_summary import summarize


class Summary(unittest.TestCase):
    def setUp(self):
        self.e=dict(kind='clue',policy='stripe',n=2,quota=2,seed=1,wall=2,unique=1,
                    rows=[dict(job=i,agent=i,t=0,end=1.5,first=.05,foreign=False,
                               ok=True,nt=8) for i in range(2)])

    def test_denominators(self):
        r,=summarize([self.e])
        self.assertEqual((r['mean_per_worker'],r['aggregate'],r['results_per_minute']),(4,8,30))

    def test_reject_partial(self):
        with self.assertRaises(ValueError):
            list(summarize([self.e,self.e]))
        with self.assertRaises(ValueError):
            list(summarize([dict(self.e,rows=self.e['rows'][:1])]))
        self.e['rows'][0]['ok']=False
        with self.assertRaises(ValueError):
            list(summarize([self.e]))
