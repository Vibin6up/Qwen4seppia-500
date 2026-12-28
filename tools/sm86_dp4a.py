"""Compile the existing Q8_0 one-row helper only in the dense s8tc translation unit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp

from sm86_pool import DENSE,ENGINE
from sm86_audit import resources

HEADER='2251b434cd36c7cd85be89abab0dcbe50f0f1de75b875aae75699e982c82869a'
SOURCE='a6b73df7e0b0f075cf6184df90913c744f6c8944597984876ac46b854132cbbf'


def build(root,pool,out):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    item,=[x for x in json.loads((root/'compile_commands.json').read_text()) if x['file'].endswith('/dense/s8tc.cu')]
    src=Path(item['file'])
    h=src.with_name('s8tc_device.cuh')
    if (hashlib.sha256(src.read_bytes()).hexdigest()!=SOURCE or
            hashlib.sha256(h.read_bytes()).hexdigest()!=HEADER):
        raise ValueError('wrong dense version')
    out.mkdir(parents=True)
    path=out/src.name
    old='m1_use_dp4a(weights::DenseFormat /*fmt*/) noexcept {\n    return false;'
    new='m1_use_dp4a(weights::DenseFormat fmt) noexcept {\n    return fmt == weights::DenseFormat::q8_0;'
    (out/h.name).write_text(h.read_text().replace(old,new))
    path.write_text(src.read_text().replace('"kernels/dense/s8tc_device.cuh"','"s8tc_device.cuh"'))
    obj=out/(src.name+'.o')
    cmd=shlex.split(item['command'])
    cmd[cmd.index(str(src))]=str(path)
    cmd[cmd.index('-o')+1]=str(obj)
    with (out/'build.log').open('x') as log:
        sp.run(cmd+['-Xptxas=-v'],check=True,stdout=log,stderr=sp.STDOUT,cwd=root,
               env=dict(os.environ,TMPDIR=str(out)))
    kernels=resources((out/'build.log').read_text())
    if not kernels or any(r['loads'] or r['stores'] or r['stack'] for r in kernels.values()):
        raise ValueError('missing kernel resources or new local traffic')
    archive=out/DENSE
    shutil.copyfile(root/DENSE,archive)
    if sp.check_output(['ar','t',archive],text=True).splitlines().count(obj.name)!=1:
        raise ValueError('unexpected member')
    sp.run(['ar','rs',archive,obj],check=True)
    link=shlex.split(sp.check_output(['ninja','-t','commands','seppia'],cwd=root,text=True).splitlines()[-1])
    if link[:2]!=[':', '&&'] or link[-2:]!=['&&',':'] or link.count(ENGINE)!=1 or link.count(DENSE)!=1:
        raise ValueError('unexpected link')
    link=link[2:-2]
    link[link.index(ENGINE)]=str(pool/ENGINE)
    link[link.index(DENSE)]=str(archive)
    link[link.index('-o')+1]=str(out/'dp4a')
    link=['-Wl,--dependency-file='+str(out/'dp4a.d') if arg.startswith('-Wl,--dependency-file=') else arg for arg in link]
    sp.run(link,cwd=root,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','pool','out'):
        parser.add_argument(k,type=Path)
    build(*(v.resolve() for v in vars(parser.parse_args()).values()))
