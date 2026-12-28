import copy
import unittest

from sm86_layout import special,M


class Layout(unittest.TestCase):
    def test_exact_shape(self):
        for slots in (1,8):
            shape=dict(ctx_tokens=M,pool_slots=slots,prefill_chunk_tokens=1536,
                       reserved_pages=M//16,checkpoint_slots=1,suffix_slots=1,
                       neural_slots=1,verify_rows=0,kv_format='int8',expert_slots=[256]*40)
            p=dict(layout_v1={'shape':shape},is_feasible=True,fitted_ctx_tokens=M,
                   resident_pages=8704,spec={'kind':'hybrid'},resolved_kv_format='int8',
                   has_spilled_experts=False,expert_ram_bytes=0,expert_backing='none',
                   resident_layers=40,cards=[dict(estimated_free_vram_bytes=512*M)])
            special(p,slots)
            for k,v in [('neural_slots',8),('verify_rows',32),('expert_slots',[255]*40)]:
                bad=copy.deepcopy(p)
                bad['layout_v1']['shape'][k]=v
                with self.assertRaises(ValueError):
                    special(bad,slots)
            with self.assertRaises(ValueError):
                special(dict(p,cards=[dict(estimated_free_vram_bytes=512*M-1)]),slots)
