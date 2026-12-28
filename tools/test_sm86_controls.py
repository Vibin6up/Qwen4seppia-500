import unittest
from sm86_controls import modify


class OptIn(unittest.TestCase):
    source = """active134=bounded_restore && !warm_graph;
if (window_plan.use_spec && bounded_restore) {
    static_cast<float>(std::min(3, behind) - k) * 0.60f;
}"""

    def test_bounded(self):
        text=modify(self.source)
        for opt in ('FE_NO_PREVIEW','FE_FIXED_PLAN','FE_LIGHT_BALANCE'):
            self.assertEqual(text.count(opt),1)
        self.assertIn('bounded_restore && !warm_graph && !',text)
        self.assertIn('window_plan.use_spec && bounded_restore && !',text)
        self.assertIn('? 0.20f : 0.60f',text)

    def test_mismatch(self):
        for s in ['',self.source*2,self.source.replace('0.60f','0.55f')]:
            with self.assertRaises(ValueError):
                modify(s)
