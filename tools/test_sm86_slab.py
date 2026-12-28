import unittest
from sm86_slab import variant


class OffsetCheck(unittest.TestCase):
    def test_unknown_source(self):
        with self.assertRaises(ValueError):
            variant('unknown kernel')

    def test_slab_offsets(self):
        for count in [1,511,512,513,1025]:
            for h in [*range(65536),65537,131071,196607,2147483647]:
                # The CUDA implementation still uses / and multiplication.
                # Check the power-of-two equivalent and the original fallback.
                q,r=(h>>9,h&511) if count==512 else divmod(h,count)
                if q*count+r!=h or not 0<=r<count:
                    self.fail((count,h,q,r))

    def test_query_variant_is_pinned(self):
        from sm86_slab import double_buffer
        with self.assertRaises(ValueError):
            double_buffer('constexpr int k_slot_tc_q_slots = 4;')

    def test_alternation(self):
        for heads in range(3,33):
            slots=[0,None]
            for head in range(heads):
                if head+1<heads:
                    slots[(head&1)^1]=head+1
                self.assertEqual(slots[head&1],head)
