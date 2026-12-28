import io
import time
import unittest

from sm86_refill import item,metrics,run


class Refill(unittest.TestCase):
    def test_run(self):
        for mixed in (True,False):
            self.assertEqual(len({item(mixed,i,j)[1][1] for i in range(8) for j in range(4)}),32)
            for refill in (True,False):
                def mock(k,i,job,foreign,gate):
                    gate.wait(timeout=3)
                    t=time.monotonic()
                    time.sleep(0.002)
                    return dict(i=i,start=t,end=time.monotonic(),nt=8,ok=i>0,foreign=False)
                log=io.StringIO()
                result=run(mixed,refill,log,request=mock)
                self.assertEqual(result['passed'],28)
                self.assertEqual(len(log.getvalue().splitlines()),33)
                self.assertAlmostEqual(result['useful']/result['aggregate'],.875)

    def test_error(self):
        with self.assertRaises(ValueError):
            metrics([])

    def test_prose(self):
        from unittest.mock import patch
        from sm86_refill import send
        kind,job=item(True,1,0)
        for text,ok,foreign in [(job[1],True,False),('run_123456789',False,True),('wrong',False,False)]:
            with patch('sm86_refill.call',return_value=(text,dict(finish='stop'))):
                r=send(kind,1,job,set(),None)
                self.assertEqual((r['ok'],r['foreign']),(ok,foreign))
