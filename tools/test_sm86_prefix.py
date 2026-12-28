import io
import json
import unittest

import sm86_prefix as p


class Prefix(unittest.TestCase):
    def test_markers(self):
        for i in range(8):
            for kind in ['branch','correct','mutation']:
                m,y=p.case(i,kind)
                self.assertEqual(m[0]==p.shared()[0],kind!='mutation')
                self.assertEqual(y.split()[2],str(p.private(i)+17*(kind=='correct')))
                self.assertEqual(y.split()[0],str(5604297+int(kind=='mutation')))
        self.assertEqual(p.case(0,'swap'),p.case(1,'branch'))

    def test_runs(self):
        def fake(m,cache,limit,gate=None):
            row=dict(finish='stop',cached=0)
            if not gate:return 'OK',row
            gate.wait(timeout=5)
            i=int(m[2]['content'].split()[1][0])
            kind='correct' if len(m)==5 else 'mutation' if '5604298' in m[0]['content'] else 'branch'
            self.assertEqual(p.case(i,kind)[0],m)
            row['cached']=32000 if kind!='mutation' and cache else 0
            return p.case(i,kind)[1],row
        for mode in ('cold','normal','prime'):
            log=io.StringIO()
            p.run(log,mode,send=fake)
            self.assertEqual(json.loads(log.getvalue().splitlines()[-1])['task'],'mutation')
        def bad(m,cache,limit,gate=None):
            answer,row=fake(m,cache,limit,gate)
            return answer,{**row,'cached':0}
        with self.assertRaisesRegex(RuntimeError,'shared prefix miss'):
            p.run(io.StringIO(),'prime',send=bad)
