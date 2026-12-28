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


def build(root,pool,names,out):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    entry,=[x for x in json.loads((root/'compile_commands.json').read_text()) if x['file'].endswith('/attn/kv_resident.cu')]
    out.mkdir(parents=True)
    src=out/'kv_resident.cu'
    src.write_text(variant(Path(entry['file']).read_text()))
    obj=out/'kv_resident.cu.o'
    args=shlex.split(entry['command'])
    args[args.index('-o')+1]=str(obj)
    args[args.index(entry['file'])]=str(src)
    sp.run(args,check=True,cwd=root,env=dict(os.environ,TMPDIR=str(out)))
    rows={k:v for k,v in inspect(obj).items() if 'kv_resident_copy_kernel' in k}
    if len(rows)!=6 or any(v.get('LDL') or v.get('STL') or v['STACK'] for v in rows.values()):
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
    args[args.index('-o')+1]=str(out/'slab')
    args=['-Wl,--dependency-file='+str(out/'slab.d') if v.startswith('-Wl,--dependency-file=') else v for v in args]
    sp.run(args,cwd=root,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('root','pool','names','out'):
        parser.add_argument(field,type=Path)
    build(*(v.resolve() for v in vars(parser.parse_args()).values()))
