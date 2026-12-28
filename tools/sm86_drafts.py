"""FE drafter controls and exact planner checks."""
M=1<<20
def draft(c,mode,slots,depth):
    c[c.index('--max-batch')+1]=str(slots)
    c[c.index('--drafter')+1]=mode
    if mode in ('none','suffix'):
        i=c.index('--drafter-path')
        del c[i:i+2]
        c[c.index('--quant')+1]='kv=int8,dense=int8'
    if depth==0:
        i=c.index('--draft-tokens')
        del c[i:i+2]
        c[c.index('--multi-slot-spec')+1]='off'
    else:c[c.index('--draft-tokens')+1]=str(depth)
    return c


def check(plan,mode,slots,depth):
    if (mode,slots,depth) not in (('none',8,0),('none',4,0),('suffix',4,7),('hybrid',4,3),('dflash2',4,7)):
        raise ValueError("layout")
    if plan['spec']['max_verify_nodes']!=depth+1:
        raise ValueError("verify depth")
    neural=slots if mode in ('hybrid','dflash2') else 0
    suffix=slots if mode in ('hybrid','suffix') else 0
    shape=plan['layout_v1']['shape']
    fields=dict(ctx_tokens=M,pool_slots=slots,prefill_chunk_tokens=1536,
                reserved_pages=M//16,checkpoint_slots=1,suffix_slots=suffix,
                neural_slots=neural,verify_rows=32 if depth else 0,kv_format='int8',expert_slots=[256]*40)
    if any(shape.get(k)!=v for k,v in fields.items()):
        raise ValueError('unexpected slot layout')
    if (not plan['is_feasible'] or plan['fitted_ctx_tokens']!=M
            or plan['resident_pages']!=8704 or plan['spec']['kind']!=mode
            or plan['resolved_kv_format']!='int8' or plan['has_spilled_experts']
            or plan['expert_ram_bytes'] or plan['expert_backing']!='none'
            or plan['resident_layers']!=40 or plan['cards'][0]['estimated_free_vram_bytes']<512*M):
        raise ValueError('unacceptable memory plan')
