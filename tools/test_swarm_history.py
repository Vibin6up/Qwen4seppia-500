import unittest
import re
from swarm_history import measure


class Histories(unittest.TestCase):
    def test_both(self):
        for n in (2,4,8):
            for mode in ["shared","independent","cold"]:
                def send(m,cache,limit):
                    meta=dict(prompt=31899,finish='stop',cached=31872 if mode=="shared" else 0)
                    if len(m)==1:
                        return "OK",meta
                    key=re.search(r'RECORD (\d)',m[2]["content"])[1]
                    leaf=re.search(r'Signed RECORD '+key+r' = (\d+)',m[0]["content"])[1]
                    code=re.search(r'\d{7}',m[-1]["content"])[0]
                    return f"{leaf} {code}",meta
                self.assertTrue(measure(n,mode,6912,send)["passed"])

    def test_no_teacher_after_error(self):
        def send(m,cache,limit):
            return "none",dict(finish='stop',prompt=31900,cached=0)
        trial=measure(2,"independent",6912,send)
        self.assertFalse(trial["passed"])
        self.assertEqual(len(trial["waves"]),1)
