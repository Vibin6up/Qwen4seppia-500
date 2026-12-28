"""Generate isolated Lane134 split-K naming variants from a pinned source file."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

SOURCE = 'a6b73df7e0b0f075cf6184df90913c744f6c8944597984876ac46b854132cbbf'
KERNEL = 's8tc_gemv_16r_sk_kernel'


def variant(source, arm):
    if sha256(source).hexdigest() != SOURCE:
        raise ValueError('Expected the Lane134 s8tc.cu input')
    text = source.decode()
    if arm == 'base':
        return text
    if arm not in ('control', 'cutlass'):
        raise ValueError('unknown comparison')
    name = KERNEL + '_' + arm
    # Keep q4_k unchanged. Previous offline assembly produced a spill in that format.
    start = text.rindex('template <', 0, text.index(KERNEL))
    end = text.index('\n}', text.index(KERNEL)) + 2
    definition = text[start:end].replace(KERNEL, name)
    pattern = re.compile(r'(?m)^( +)(CUDA_CHECK\(pdl_launch\(' + KERNEL + r'<[^;]+?\);)')

    def select(match):
        pad, call = match.groups()
        return (pad + 'if constexpr (Fmt == weights::DenseFormat::q4_k) {\n'
                + pad + '    ' + call + '\n' + pad + '} else {\n'
                + pad + '    ' + call.replace(KERNEL, name) + '\n' + pad + '}')

    tail, replacements = pattern.subn(select, text[end:])
    if replacements != 2:
        raise ValueError('expected two dispatch sites')
    return text[:end] + '\n\n' + definition + tail


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    for arm in ('base', 'control', 'cutlass'):
        directory = args.out / arm
        directory.mkdir(exist_ok=False, parents=True)
        (directory / 's8tc.cu').write_text(variant(raw, arm))
