"""Limit planner verification scratch while retaining the restored page guard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp

from sm86_audit import ARMS, DENSE

PINS = {'plan.cpp':'f6c922f4792d2927b7417791d880549ff004dbd939f5e91880afa0be98b0d7cf',
        'options.cpp':'ddfc3ef524b7d0167d98abe0de7d71f53dc3e87c9196403a89dc690d2134602d'}
ENGINE = 'libseppia_engine_host.a'


def limit(data, file, rows):
    if rows not in (16,32,64,128) or hashlib.sha256(data).hexdigest()!=PINS[file]:
        raise ValueError('wrong planner or capacity')
    old='draft::k_batch_max_verify_rows'
    text=data.decode()
    if text.count(old)!=1:
        raise ValueError('unexpected planner')
    return text.replace(old, f'std::min({rows}, {old})')


def build(root, names, out, rows):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    out.mkdir(parents=True)
    table=json.loads((root / 'compile_commands.json').read_text())
    archive=out / ENGINE
    shutil.copyfile(root / ENGINE, archive)
    for file in PINS:
        item,=[x for x in table if x['file'].endswith('/engine/'+file)]
        source=out/file
        source.write_text(limit(Path(item['file']).read_bytes(),file,rows))
        obj=out/(file+'.o')
        args=shlex.split(item['command'])
        args[args.index('-o')+1]=str(obj)
        args[args.index(item['file'])]=str(source)
        sp.run(args,check=True,cwd=root)
        sp.run(['ar','rs',archive,obj],check=True)
    lines=sp.check_output(['ninja','-t','commands','seppia'],cwd=root,text=True)
    cmd=shlex.split(lines.splitlines()[-1])
    if cmd[:2]!=[':', '&&'] or cmd[-2:]!=['&&',':'] or cmd.count(ENGINE)!=1 or cmd.count(DENSE)!=1:
        raise ValueError('unexpected link rule')
    cmd=cmd[2:-2]
    cmd[cmd.index(ENGINE)]=str(archive)
    for arm in ARMS:
        link=cmd.copy()
        link[link.index(DENSE)]=str(names/arm/DENSE)
        link[link.index('-o')+1]=str(out/arm)
        link=['-Wl,--dependency-file='+str(out/(arm+'.d')) if x.startswith('-Wl,--dependency-file=') else x for x in link]
        sp.run(link,cwd=root,check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('root','names','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--rows',type=int,required=True)
    a=ap.parse_args()
    build(a.root.resolve(),a.names.resolve(),a.out.resolve(),a.rows)
