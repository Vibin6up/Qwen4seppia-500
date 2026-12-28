import unittest
import handover as h

class Mail(unittest.TestCase):
    def test_routes(self):
        for seed in (4912,4913):
            data = [h.directory(seed,i) for i in range(8)]
            def send(m):
                q = m[0]["content"]
                for l,c,r,d in data:
                    if q == l:
                        return c,dict(finish="stop")
                    if q.startswith(r) and q.endswith("Color = "+c):
                        return d,dict(finish="stop")
                raise ValueError()
            for n in (2,4,8):
                for p in ("barrier","direct","broadcast"):
                    rec=h.trial(n,seed,p,send)
                    self.assertEqual(rec["unique"],8)
                    self.assertEqual(rec["sent"],8*n if p=="broadcast" else 8)

    def test_scoped(self):
        board=h.Board(1,4,"direct")
        with self.assertRaises(ValueError):
            board.post(2,1,1,"x")
        board.post(1,1,1,"event")
        board.post(1,1,1,"duplicate")
        self.assertEqual(board.read(1,1),"event")
        self.assertEqual((board.sent,board.reads,board.ignored),(1,1,1))
