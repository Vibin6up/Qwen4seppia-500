"""Offline SM86 local-memory and instruction screening across the Lane134 build."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
from tempfile import TemporaryDirectory

MODULES = ['attn/kv_resident','attn/qsa_score','attn/qsa_select','attn/gqa_decode_paged',
           'attn/gqa_decode_tc','dense/s8tc','dense/router','moe/wgemm_q8',
           'moe/up_kquant','moe/down_kquant','gdn/recurrent',
           *('dflash2/kernels/'+s for s in ('attn','gemv','q4_topk','select_tree','select_walk'))]
WATCH = re.compile(r'\b(LDL|STL|IMMA|HMMA|IDP|IDP4A|MUFU|BAR|MEMBAR|ATOM|RED|SHFL|LDGSTS|LDSM)\b')


def inspect(path):
    data={}
    with TemporaryDirectory(dir=path.parent) as tmp:
        name=Path(tmp)/'code'
        with name.open('wb') as f:
            sp.run(['cuobjdump','-sass',path],stdout=f,check=True)
        with name.open() as f:
            for line in f:
                if 'Function :' in line:
                    symbol=line.split('Function :')[1].strip()
                    if symbol in data:
                        raise ValueError('expected a single architecture')
                    counts=Counter()
                    data[symbol]=counts
                elif match:=WATCH.search(line):
                    counts[match[1]]+=1
        report=sp.check_output(['cuobjdump','-res-usage',path],text=True)
        if 'sm_86' not in report or not data:
            raise ValueError('no SM86 data')
        for k,v in re.findall(r'Function\s+([^\s:]+):\s*\n([^\n]+)',report):
            if k in data:
                data[k].update({key:int(value) for key,value in re.findall(r'(REG|STACK|SHARED|LOCAL):(\d+)',v)})
    if not all('STACK' in counts and 'REG' in counts for counts in data.values()):
        raise ValueError('missing stack or register fields')
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    with args.out.open('x') as log:
        for module in MODULES:
            path,=args.build.glob('CMakeFiles/**/'+module+'.cu.o')
            data=inspect(path)
            print(json.dumps(dict(module=module,object_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  symbols=data)),file=log,flush=True)
            print(module,len(data),*(sum(bool(c[key]) for c in data.values()) for key in
                                      ('STACK','LDL','STL','IMMA','HMMA','MUFU','ATOM','RED','BAR')),flush=True)


if __name__=='__main__':
    main()
