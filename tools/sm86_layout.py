"""Check special layouts separately from the standard FE 8-worker control."""
M=1<<20


def special(plan, slots):
    """A real single slot or eight pool slots with multi-worker speculation disabled."""
    if slots not in (1,8):
        raise ValueError('unknown layout')
    shape=plan['layout_v1']['shape']
    fields=dict(ctx_tokens=M,pool_slots=slots,prefill_chunk_tokens=1536,
                reserved_pages=M//16,checkpoint_slots=1,suffix_slots=1,
                neural_slots=1,verify_rows=0,kv_format='int8',expert_slots=[256]*40)
    if any(shape.get(k)!=v for k,v in fields.items()):
        raise ValueError('unexpected slot layout')
    if (not plan['is_feasible'] or plan['fitted_ctx_tokens']!=M
            or plan['resident_pages']!=8704 or plan['spec']['kind']!='hybrid'
            or plan['resolved_kv_format']!='int8' or plan['has_spilled_experts']
            or plan['expert_ram_bytes'] or plan['expert_backing']!='none'
            or plan['resident_layers']!=40 or plan['cards'][0]['estimated_free_vram_bytes']<512*M):
        raise ValueError('unacceptable memory plan')
