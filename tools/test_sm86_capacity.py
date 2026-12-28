import unittest

import lane_bench as b
import sm86_capacity as c


class Capacity(unittest.TestCase):
    def test_profiles(self):
        for layout,(ref,n,budget) in c.LAYOUTS.items():
            p=c.profile(b,layout)
            self.assertEqual(p.workers*p.budget,3145728)
            codes=set()
            for i in range(p.workers):
                m,y,cap,idx=c.make(b,layout,'edit',i)
                src,ans=b.example(i,'edit',ref,direct_edit=True)
                self.assertEqual((y,m[1:],cap,idx),(ans,src[1:],192,None))
                text=m[0]['content']
                self.assertEqual(text.count('SIGNED RECORD '),3)
                self.assertEqual(text.count(f'Log {i}-'),n)
                keys=b.markers(text+y)
                self.assertEqual(len(keys),4)
                self.assertFalse(keys & codes)
                codes.update(keys)
            self.assertEqual(len(codes),4*p.workers)
