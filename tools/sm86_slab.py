"""Specialize the 512-page slab division only in demand fetches, with a runtime fallback."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp
from sm86_pool import ENGINE,DENSE
from sm86_inventory import inspect

PIN='54876c7b427717beb048d80b70673094c3d34c6e218add0b7b6d1d14adf78067'
ATTN='libseppia_kernels_attn.a'


def variant(text):
    if hashlib.sha256(text.encode()).hexdigest()!=PIN:
        raise ValueError('wrong resident kernel')
    a=text.index('template <int NRuns, int Block>\n__global__ void __launch_bounds__(Block, 2)\nkv_resident_copy_kernel')
    b=text.index('    pdl_launch_dependents();\n}',a)
    patch=text[a:b].replace('int Block>', 'int Block, int Fixed>')
    patch=patch.replace('int slab_pages,','int dynamic_pages,')
    patch=patch.replace('    pdl_wait_fenced(zero_opaque);',
        '    const int slab_pages = Fixed ? Fixed : dynamic_pages;\n    pdl_wait_fenced(zero_opaque);')
    text=text[:a]+patch+text[b:]
    a=text.index('    CUDA_CHECK(pdl_launch(kv_resident_copy_kernel<')
    b=text.index('\n}',a)
    call=text[a:b].replace('<NRuns, k_copy_block>','<NRuns, k_copy_block, Fixed>')
    return text[:a]+'''    auto launch = [&]<int Fixed>() {
    '''+call+'''
    };
    if (args.slab_pages == 512) launch.template operator()<512>();
    else launch.template operator()<0>();'''+text[b:]


def double_buffer(text):
    expected='51bcaaa5eb31a4dcfdba05355332ef6b806bd3268fabf634f1c872cc8c6ba677'
    if hashlib.sha256(text.encode()).hexdigest()!=expected:
        raise ValueError('wrong query scoring kernel')
    return text.replace('constexpr int k_slot_tc_q_slots = 4;',
                        'constexpr int k_slot_tc_q_slots = 2;')


def build(root,pool,names,out,queries=False):
    unit,kernel,count,edit,dest=(
        ('qsa_select','qsa_score_slots_paged_tc_kernel',1,double_buffer,'queries') if queries else
        ('kv_resident','kv_resident_copy_kernel',6,variant,'slab'))
    os.environ['CUDA_VISIBLE_DEVICES']=''
    entry,=[x for x in json.loads((root/'compile_commands.json').read_text()) if x['file'].endswith('/attn/'+unit+'.cu')]
    out.mkdir(parents=True)
    src=out/(unit+'.cu')
    src.write_text(edit(Path(entry['file']).read_text()))
    obj=out/(unit+'.cu.o')
    args=shlex.split(entry['command'])
    args[args.index('-o')+1]=str(obj)
    args[args.index(entry['file'])]=str(src)
    sp.run(args,check=True,cwd=root,env=dict(os.environ,TMPDIR=str(out)))
    rows={k:v for k,v in inspect(obj).items() if kernel in k}
    if len(rows)!=count or any(v.get('LDL') or v.get('STL') or v['STACK'] for v in rows.values()):
        raise ValueError('unexpected compiler report')
    print(json.dumps(rows))
    shutil.copyfile(root/ATTN,out/ATTN)
    if sp.check_output(['ar','t',out/ATTN],text=True).splitlines().count(obj.name)!=1:
        raise ValueError('unexpected member')
    sp.run(['ar','rs',out/ATTN,obj],check=True)
    args=shlex.split(sp.check_output(['ninja','-t','commands','seppia'],cwd=root,text=True).splitlines()[-1])
    if args[:2]!=[':', '&&'] or args[-2:]!=['&&',':']:
        raise ValueError('unexpected link')
    args=args[2:-2]
    for lib,folder in [(ATTN,out),(DENSE,names/'base'),(ENGINE,pool)]:
        if args.count(lib)!=1:
            raise ValueError('unexpected link inputs')
        args[args.index(lib)]=str(folder/lib)
    args[args.index('-o')+1]=str(out/dest)
    args=['-Wl,--dependency-file='+str(out/(dest+'.d')) if v.startswith('-Wl,--dependency-file=') else v for v in args]
    sp.run(args,cwd=root,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('root','pool','names','out'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--queries',action='store_true',
                        help='instead use the existing two-buffer query path for four heads')
    args=parser.parse_args()
    build(args.root.resolve(),args.pool.resolve(),args.names.resolve(),args.out.resolve(),args.queries)
