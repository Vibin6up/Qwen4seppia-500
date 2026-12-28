import unittest
from sm86_drafts import draft,check,M


class Draft(unittest.TestCase):
    def test_resolved(self):
        for mode,slots,depth,neural,suffix,rows in [
                ('hybrid',4,3,4,4,32),('dflash2',4,7,4,0,32),
                ('suffix',4,7,0,4,32),('none',4,0,0,0,0),('none',8,0,0,0,0)]:
            args=draft('--max-batch 8 --drafter hybrid --quant kv=int8,dense=int8,drafter=int8 --draft-tokens 7 --drafter-path D --multi-slot-spec on'.split(),mode,slots,depth)
            self.assertEqual('--drafter-path' in args,neural>0)
            self.assertEqual('--draft-tokens' in args,depth>0)
            self.assertEqual(args[args.index('--drafter')+1],mode)
            self.assertEqual(args[-1],'on' if depth else 'off')
            shape=dict(ctx_tokens=M,pool_slots=slots,prefill_chunk_tokens=1536,
                       reserved_pages=M//16,checkpoint_slots=1,suffix_slots=suffix,
                       neural_slots=neural,verify_rows=rows,kv_format='int8',expert_slots=[256]*40)
            plan=dict(spec=dict(kind=mode,max_verify_nodes=depth+1),layout_v1=dict(shape=shape),
                      is_feasible=True,fitted_ctx_tokens=M,resident_pages=8704,
                      resolved_kv_format='int8',has_spilled_experts=False,expert_ram_bytes=0,
                      expert_backing='none',resident_layers=40,cards=[dict(estimated_free_vram_bytes=512*M)])
            check(plan,mode,slots,depth)
            for k in ('pool_slots','suffix_slots','neural_slots','verify_rows','checkpoint_slots'):
                shape[k]+=1
                with self.assertRaises(ValueError):
                    check(plan,mode,slots,depth)
                shape[k]-=1
            with self.assertRaises(ValueError):
                check(dict(plan,has_spilled_experts=True),mode,slots,depth)
            with self.assertRaises(ValueError):
                check(dict(plan,spec=dict(kind='auto',max_verify_nodes=depth+1)),mode,slots,depth)
