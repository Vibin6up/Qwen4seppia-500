import io
import json
import unittest
from unittest.mock import patch
import sm86_focus as f


class Focus(unittest.TestCase):
    def test_ambiguous(self):
        q,_=f.example(f.SEED,1,0)
        for text in ('noise',q.replace(' APPROVED ',' invalid '),q.replace(' deployment ',' deploy '),
                     q.replace(' routing.txt ',' x ')):
            self.assertEqual(f.excerpts(text),(text,True))

    def test_known_cases(self):
        seen=[]
        def send(prompt,limit,seed):
            i=len(seen)
            seen.append(seed)
            _,ref=f.example(f.SEED,i,0)
            self.assertTrue(all(k in prompt for k in ref['evidence']))
            self.assertIn(' DRAFT ',prompt)
            self.assertIn('revision 26 APPROVED',prompt)
            self.assertLess(len(prompt),1800)
            self.assertTrue(prompt.endswith(f.CLARIFY))
            self.assertEqual((seed,limit),(f.SEED+i,256))
            return json.dumps(ref),dict(nt=80,finish='stop')
        log=io.StringIO()
        with patch('sm86_focus.time.sleep'):
            f.run(log,send)
        rows=[json.loads(x) for x in log.getvalue().splitlines()]
        self.assertEqual(len(rows),3)
        self.assertTrue(all(x['strict']['ok'] and not x['expanded'] for x in rows))
