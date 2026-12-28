import io
import json
import unittest
from unittest.mock import patch
import sm86_reason as m


class Reason(unittest.TestCase):
    def test_selection(self):
        for i in range(8):
            q,ref=m.example(184,i,131072)
            s=m.select(q)
            self.assertTrue(all(x in s for x in ref['evidence']))
            self.assertNotIn('Log ',s)
            self.assertIn('DRAFT',s)
            self.assertNotIn('-test ',s)
            with self.assertRaises(ValueError):
                m.select(q.replace('served by','served near'))

    def test_modes(self):
        with patch('sm86_reason.time.sleep'):
            for mode,count in [('fast',6),('think',6),('review',12),('history',3),('compact',3),('select',3)]:
                log=io.StringIO()
                def send(msgs,think):
                    self.assertEqual(think,mode=='think')
                    i=len(log.getvalue().splitlines())//(2 if mode=='review' else 1)
                    want=m.example(183 if count>3 else 184,i,0)[1]
                    return json.dumps(want),dict(finish='stop',prompt=130000)
                m.run(log,mode,send)
                rows=list(map(json.loads,log.getvalue().splitlines()))
                self.assertEqual(count,len(rows))
                self.assertTrue(all(r['ok'] for r in rows))
