"""Link TRACE161 against the FE control, leaving the original build intact."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp

from sm86_pool import ENGINE, DENSE

FILES = {
    'engine/loop_decode.cpp': ENGINE,
    'models/qwen4/forward.cpp': 'libseppia_model_qwen4.a',
    'models/common/kv_resident.cpp': 'libseppia_models_common.a',
}


def trace(root, names, pool, out, pages=False, routes=False, union24=False, demand86=False):
    if demand86:
        union24=True
    os.environ['CUDA_VISIBLE_DEVICES']=''
    out.mkdir(parents=True)
    table=json.loads((root/'compile_commands.json').read_text())
    patch=Path(__file__).resolve().parents[1]/'patches'/('pages179.patch' if pages else 'trace161.patch')
    files={'models/common/kv_resident.cpp':FILES['models/common/kv_resident.cpp']} if pages else FILES
    if routes:
        if pages:
            raise ValueError('separate trace builds required')
        patch=patch.with_name('routes176.patch')
        files={k:v for k,v in FILES.items() if 'kv_resident' not in k}
    if union24:
        if pages or routes:
            raise ValueError('independent union24 build only')
        patch=patch.with_name('union24.patch')
        files={**FILES,'kernels/attn/kv_resident.cu':'libseppia_kernels_attn.a'}
        (out/'src').mkdir()
        shutil.copyfile(patch.with_name('union24.h'),out/'src/union24.h')
    for file in files:
        dest=out/'src'/file
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(root.parent/'source/src'/file,dest)
    sp.run(['patch','--batch','--fuzz=0','-p1','-i',patch],cwd=out,check=True)
    if demand86:
        sp.run(['patch','--batch','--fuzz=0','-p1','-i',patch.with_name('demand86.patch')],
               cwd=out,check=True)
    for file,archive in files.items():
        item,=[x for x in table if x['file'].endswith('/src/'+file)]
        obj=out/(Path(file).name+'.o')
        args=shlex.split(item['command'])
        args[args.index('-o')+1]=str(obj)
        args[args.index(item['file'])]=str(out/'src'/file)
        args.insert(1,'-I'+str(out/'src'))
        sp.run(args,check=True,cwd=root)
        original=(pool if archive==ENGINE else root)/archive
        members=sp.check_output(['ar','t',original],text=True).splitlines()
        if members.count(obj.name)>1 and archive!=ENGINE:
            # qwen4 and qwen4/mtp both supply forward.cpp.o. Preserve object order.
            rules=sp.check_output(['ninja','-t','commands',archive],cwd=root,text=True)
            command=shlex.split(rules.splitlines()[-1])
            first=command.index('qc')+2
            objects=command[first:command.index('&&',first)]
            if [Path(x).name for x in objects]!=members:
                raise ValueError('unexpected archive members')
            index=objects.index(str(Path(item['output']).relative_to(root)))
            objects[index]=str(obj)
            sp.run(['ar','qcs',out/archive,*objects],cwd=root,check=True)
            continue
        if members.count(obj.name)!=1:
            raise ValueError(obj.name)
        shutil.copyfile(original,out/archive)
        sp.run(['ar','rs',out/archive,obj],check=True)
    lines=sp.check_output(['ninja','-t','commands','seppia'],cwd=root,text=True)
    cmd=shlex.split(lines.splitlines()[-1])
    if cmd[:2]!=[':', '&&'] or cmd[-2:]!=['&&',':']:
        raise ValueError('unexpected link rule')
    cmd=cmd[2:-2]
    for lib in (*{**FILES,**files}.values(),DENSE):
        if cmd.count(lib)!=1:
            raise ValueError('unexpected library count '+lib)
        cmd[cmd.index(lib)]=str((names/'base' if lib==DENSE else out if lib in files.values() else pool if lib==ENGINE else root)/lib)
    cmd[cmd.index('-o')+1]=str(out/'trace')
    cmd=['-Wl,--dependency-file='+str(out/'trace.d') if x.startswith('-Wl,--dependency-file=') else x for x in cmd]
    sp.run(cmd,cwd=root,check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--union24',action='store_true')
    mode.add_argument('--demand86',action='store_true',
                      help='Build the demand-only RESOLVE-B and WIDE-B executable')
    ap.add_argument('--routes',action='store_true')
    ap.add_argument('--pages',action='store_true')
    for arg in ('root','names','pool','out'):
        ap.add_argument(arg,type=Path)
    a=ap.parse_args()
    trace(a.root.resolve(),a.names.resolve(),a.pool.resolve(),a.out.resolve(),a.pages,a.routes,a.union24,a.demand86)
