"""Offline build of the FE controls. All changes are opt-in per process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp

from sm86_pool import ENGINE,DENSE

PIN='2548b7e37a50f3f66975e8c2439b78c310ed3a0cc139e4c2beedc3f0dadfeeb5'


def modify(source):
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(old)
        source=source.replace(old,new)
    replace('active134=bounded_restore && !warm_graph;',
            'active134=bounded_restore && !warm_graph && !std::getenv("FE_NO_PREVIEW");')
    replace('if (window_plan.use_spec && bounded_restore) {',
            'if (window_plan.use_spec && bounded_restore && !std::getenv("FE_FIXED_PLAN")) {')
    replace('static_cast<float>(std::min(3, behind) - k) * 0.60f;',
            'static_cast<float>(std::min(3, behind) - k) * (std::getenv("FE_LIGHT_BALANCE") ? 0.20f : 0.60f);')
    return source


def build(root,names,pool,out):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    table=json.loads((root/'compile_commands.json').read_text())
    item,=[x for x in table if x['file'].endswith('/src/engine/loop_decode.cpp')]
    path=Path(item['file'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:
        raise ValueError('unexpected engine version')
    out.mkdir(parents=True)
    src=out/path.name
    src.write_text(modify(path.read_text()))
    obj=out/(src.name+'.o')
    cmd=shlex.split(item['command'])
    cmd[cmd.index('-o')+1]=str(obj)
    cmd[cmd.index(str(path))]=str(src)
    cmd.insert(1,'-I'+str(path.parent))
    sp.run(cmd,cwd=root,check=True)
    archive=out/ENGINE
    shutil.copyfile(pool/ENGINE,archive)
    if sp.check_output(['ar','t',archive],text=True).splitlines().count(obj.name)!=1:
        raise ValueError('engine archive mismatch')
    sp.run(['ar','rs',archive,obj],check=True)
    link=shlex.split(sp.check_output(['ninja','-t','commands','seppia'],cwd=root,text=True).splitlines()[-1])
    if link[:2]!=[':', '&&'] or link[-2:]!=['&&',':'] or link.count(ENGINE)!=1 or link.count(DENSE)!=1:
        raise ValueError('link mismatch')
    link=link[2:-2]
    link[link.index(ENGINE)]=str(archive)
    link[link.index(DENSE)]=str(names/'base'/DENSE)
    link[link.index('-o')+1]=str(out/'controls')
    link=['-Wl,--dependency-file='+str(out/'controls.d') if arg.startswith('-Wl,--dependency-file=') else arg for arg in link]
    sp.run(link,cwd=root,check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('root','names','pool','out'):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    build(*[p.resolve() for p in vars(args).values()])
