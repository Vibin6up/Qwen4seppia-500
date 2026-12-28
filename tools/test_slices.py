from io import StringIO
import unittest
import slices

class Boundary(unittest.TestCase):
    def test_honest(self):
        names = "red blue gold green west east north south".split()
        table={b' '+x.encode():i for i,x in enumerate(names)}
        def post(ids,cap,reuse):
            first = ids[0]
            return [" "+names[first]] * cap,0,{}
        log=StringIO()
        self.assertTrue(slices.check_slices(table,2,lambda:None,log,post))
        self.assertEqual(len(log.getvalue().splitlines()),22)

    def test_reject(self):
        with self.assertRaises(ValueError):
            slices.encode_tokens({},["�"])
        with self.assertRaises(KeyError):
            slices.encode_tokens({},["abc"])
