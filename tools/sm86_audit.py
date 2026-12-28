"""Build and inspect Lane134 naming arms without running a GPU workload."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess as sp
from tempfile import TemporaryDirectory

from sm86_names import KERNEL, variant

ARMS = ('base', 'control', 'cutlass')
DENSE = 'libseppia_kernels_dense.a'


def canonical(symbol):
    # Match the full template arguments. Ignore the translation unit's changing
    # anonymous namespace and the identifier length in the mangled name.
    match = re.search(r'_7_s8tc_cu_[0-9a-f]{8}\d+(s8tc_\w+?)(?=ILNS_)(.*)$', symbol)
    if not match:
        raise ValueError('unknown kernel symbol ' + symbol)
    family, args = match.groups()
    return re.sub(r'^' + KERNEL + r'_(control|cutlass)$', KERNEL, family) + args


def resources(log):
    rows = {}
    for chunk in log.split("Compiling entry function '")[1:]:
        symbol = chunk.split("'")[0]
        stack = re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', chunk)
        regs = re.search(r'Used (\d+) registers, used (\d+) barriers', chunk)
        shared = re.search(r'(\d+) bytes smem', chunk)
        if not (stack and regs) or symbol in rows:
            raise ValueError('missing or duplicate compiler report')
        rows[symbol] = dict(zip(('stack', 'stores', 'loads', 'regs', 'barriers'),
                                map(int, stack.groups() + regs.groups())))
        rows[symbol]['shared'] = int(shared[1]) if shared else 0
    if not rows:
        raise ValueError('no compiler data')
    return rows


def sections(cubin):
    data = cubin.read_bytes()
    if data[:6] != b'\x7fELF\x02\x01':
        raise ValueError('expected a little-endian 64-bit cubin')
    offset, = struct.unpack_from('<Q', data, 40)
    size, count, index = struct.unpack_from('<HHH', data, 58)
    headers = [struct.unpack_from('<IIQQQQIIQQ', data, offset + i * size) for i in range(count)]
    strings = headers[index][4]
    for header in headers:
        start = strings + header[0]
        name = data[start:data.index(b'\0', start)].decode()
        if name.startswith('.text.'):
            yield name[6:], data[header[4]:header[4]+header[5]]


def inspect(directory):
    obj = directory / 's8tc.o'
    rows = resources((directory / 'build.log').read_text())
    with TemporaryDirectory(dir=directory) as temp:
        sp.run(['cuobjdump', '-xelf', 'all', obj], cwd=temp, check=True, capture_output=True)
        cubin, = Path(temp).glob('*.cubin')
        if 'sm_86' not in cubin.name:
            raise ValueError('wrong architecture')
        for name, code in sections(cubin):
            rows[name]['code'] = sha256(code).hexdigest()
        sass = Path(temp) / 'instructions'
        with sass.open('wb') as stream:
            sp.run(['cuobjdump', '-sass', obj], stdout=stream, check=True)
        counts = {}
        op = re.compile(r'\b(LDL|STL|BAR|IMMA|HMMA|DMMA|BMMA)\b')
        with sass.open() as stream:
            for line in stream:
                if 'Function :' in line:
                    name = line.split('Function :')[1].strip()
                    counts[name] = Counter()
                elif match := op.search(line):
                    counts[name][match[1]] += 1
    table = {}
    for symbol, row in rows.items():
        key = canonical(symbol)
        if key in table or 'code' not in row or symbol not in counts:
            raise ValueError('incomplete disassembly or ambiguous pairing')
        row['ops'] = dict(counts[symbol])
        row['arm'] = next((a for a in ARMS[1:] if KERNEL + '_' + a in symbol), 'base')
        table[key] = row
    return table


def compare(tables):
    base, control, trial = (tables[a] for a in ARMS)
    if not base or base.keys() != control.keys() or base.keys() != trial.keys():
        raise ValueError('unmatched kernels')
    groups = {'renamed': [], 'excluded': [], 'other': []}
    for key in base:
        group = 'other'
        if key.startswith(KERNEL):
            group = 'excluded' if 'DenseFormatE9E' in key else 'renamed'
        for arm in ARMS:
            if tables[arm][key]['arm'] != (arm if group == 'renamed' else 'base'):
                raise ValueError('wrong dispatch ' + key)
        groups[group].append(key)
    if tuple(map(len, groups.values())) != (200, 20, 396):
        raise ValueError('unexpected number of SM86 kernels')
    summary = {}
    for label, keys in groups.items():
        result = {}
        for arm, rows in tables.items():
            result[arm] = {
                'total': len(keys),
                'changed': sum(rows[k]['code'] != base[k]['code'] for k in keys),
                'more_regs': sum(rows[k]['regs'] > base[k]['regs'] for k in keys),
                'fewer_regs': sum(rows[k]['regs'] < base[k]['regs'] for k in keys),
                'stack_or_spill': sum(any(rows[k][f] for f in ('stack','stores','loads')) for k in keys),
                'ops': dict(sum((Counter(rows[k]['ops']) for k in keys), Counter())),
            }
        summary[label] = result
    return summary


def build_objects(build, out):
    item, = [d for d in json.loads((build / 'compile_commands.json').read_text())
             if d['file'].endswith('/s8tc.cu')]
    source = Path(item['file']).read_bytes()
    for arm in ARMS:
        directory = out / arm
        directory.mkdir(parents=True)
        src = directory / 's8tc.cu'
        src.write_text(variant(source, arm))
        cmd = shlex.split(item['command'])
        cmd[cmd.index('-o')+1] = str(directory / 's8tc.o')
        cmd[cmd.index(item['file'])] = str(src)
        with (directory / 'build.log').open('x') as log:
            sp.run(cmd + ['-Xptxas=-v'], cwd=build, check=True, stdout=log,
                   stderr=sp.STDOUT, env=dict(os.environ, TMPDIR=str(directory)))


def link(build, directory):
    # Reuse the original link command but never replace files in the release.
    lines = sp.check_output(['ninja', '-t', 'commands', 'seppia'], cwd=build, text=True)
    cmd = shlex.split(lines.splitlines()[-1])
    if cmd[:2] != [':', '&&'] or cmd[-2:] != ['&&', ':'] or cmd.count(DENSE) != 1:
        raise ValueError('unexpected Ninja link rule')
    cmd = cmd[2:-2]
    archive = directory / DENSE
    obj = directory / 's8tc.cu.o'
    binary = directory / 'seppia'
    if any(p.exists() for p in (binary, obj, archive)):
        raise FileExistsError('use a fresh output directory')
    shutil.copyfile(build / DENSE, archive)
    shutil.copyfile(directory / 's8tc.o', obj)
    members = sp.check_output(['ar', 't', archive], text=True).splitlines()
    if members.count(obj.name) != 1:
        raise ValueError('expected a single s8tc object')
    sp.run(['ar', 'rs', archive, obj], check=True)
    cmd[cmd.index(DENSE)] = str(archive)
    cmd[cmd.index('-o')+1] = str(binary)
    cmd = ['-Wl,--dependency-file=' + str(directory / 'link.d')
           if x.startswith('-Wl,--dependency-file=') else x for x in cmd]
    sp.run(cmd, cwd=build, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['build', 'audit', 'link'])
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build, out = args.build_dir.resolve(), args.out.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.step == 'build':
        if out.exists():
            raise FileExistsError('use a new output directory')
        build_objects(build, out)
        return
    tables = {a: inspect(out / a) for a in ARMS}
    stats = compare(tables)
    print(json.dumps(stats, indent=2))
    if args.step == 'audit':
        with (out / 'resources.json').open('x') as f:
            json.dump(tables, f, sort_keys=True)
        return
    for arm in ARMS:
        expected = variant((build.parent / 'source/src/kernels/dense/s8tc.cu').read_bytes(), arm)
        if (out / arm / 's8tc.cu').read_text() != expected:
            raise ValueError('source differs from generated arm')
    for label, group in stats.items():
        if any(r['stack_or_spill'] or r['ops'].get('LDL') or r['ops'].get('STL')
               for r in group.values()):
            raise ValueError('inspect local memory before proceeding')
        if group['control']['changed'] or (label != 'renamed' and group['cutlass']['changed']):
            raise ValueError('unexpected code change')
    stock = build / 'CMakeFiles/seppia_kernels_dense.dir/src/kernels/dense/s8tc.cu.o'
    with TemporaryDirectory(dir=out) as temp:
        dest = Path(temp)
        sp.run(['cuobjdump', '-xelf', 'all', stock], cwd=dest, capture_output=True, check=True)
        cubin, = dest.glob('*.cubin')
        if {canonical(k): sha256(v).hexdigest() for k,v in sections(cubin)} != {
                k: row['code'] for k,row in tables['base'].items()}:
            raise ValueError('rebuilt baseline differs from release object')
    for arm in ARMS:
        link(build, out / arm)


if __name__ == '__main__':
    main()
