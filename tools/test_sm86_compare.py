import io
import json
import unittest
from unittest.mock import patch

import sm86_compare as c


class Compare(unittest.TestCase):
    def test_matched(self):
        for workers in (1,4):
            for size in c.LEN:
                cache={}
                for i in range(workers):
                    for k in ['cold','correct','edit']:
                        m,w=c.prepare(i,k,size)
                        self.assertEqual(m[0]['content'].count('SIGNED RECORD '),3)
                        cache[json.dumps(m)]=w
                    q,a=c.example(185,i,0)
                    cache[json.dumps([dict(role='user',content=q+c.CLARIFY)])]=json.dumps(a)
                def mock(m,limit,gate):
                    gate.wait(timeout=2)
                    return cache[json.dumps(m)],dict(nt=12,prompt=size-450,finish='stop')
                log=io.StringIO()
                with patch('sm86_compare.time.sleep'):
                    c.run(log,workers,size,mock)
                groups=list(map(json.loads,log.getvalue().splitlines()))
                self.assertEqual(sum(r['ok'] for g in groups for r in g['rows']),6*workers)

    def test_reject_wrong_answer_and_foreign_marker(self):
        prompt,answer=c.example(185,0,0)
        def mock(m,limit,gate):
            return (json.dumps(answer) if m[0]['content']==prompt+c.CLARIFY else 'wrong'),dict(nt=12,prompt=32248,finish='stop')
        with patch('sm86_compare.time.sleep'),self.assertRaisesRegex(RuntimeError,'context checks'):
            c.run(io.StringIO(),1,32768,mock)
        def other(m,limit,gate):
            return json.dumps(c.example(185,1,0)[1]),dict(nt=12,prompt=32248,finish='stop')
        with self.assertRaisesRegex(RuntimeError,'worker marker'):
            c.run(io.StringIO(),1,32768,other)
