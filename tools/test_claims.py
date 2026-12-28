import unittest
from claims import Registry, trial
from cooperate import puzzle

class Ticket(unittest.TestCase):
    def test_expiry(self):
        b=Registry(1,[("test","ABC")],"lease")
        b.take('a',[0],0)
        self.assertEqual(b.take('b',[0],3),0)
        self.assertFalse(b.post(1,0,'a',0,"ABC","stop",3))
        self.assertFalse(b.post(1,1,'b',0,"WRONG","stop",3))
        self.assertFalse(b.done)
        self.assertEqual(b.take('c',[0],4),0)
        self.assertTrue(b.post(1,2,'c',0,"ABC","stop",4))
        self.assertFalse(b.post(1,2,'c',0,"ABC","stop",4))

    def test_retry(self):
        def failure(m):
            return "?",dict(finish='stop')
        for n in [2,4,8]:
            for s in [3912,3913]:
                d=trial(n,"clue",s,"lease",failure,0)
                self.assertEqual((d["unique"],d["duplicates"],d["events"]),(0,0,16))
                z=trial(n,"clue",s,"once",failure,0)
                first=[r["job"] for r in z["rows"][:n]]
                self.assertEqual([r["job"] for r in z["rows"]],first*(16//n))
                self.assertEqual(z["duplicates"],16-len(set(first)))

    def test_counts(self):
        pages=dict(puzzle("clue",3912,j) for j in range(16))
        def good(m):
            return pages[m[0]["content"]], dict(finish='stop')
        x=trial(4,"clue",3912,"lease",good,0)
        self.assertEqual((x["unique"],x["failed"]),(8,0))
