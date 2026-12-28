"""CPU-only replay of Seppia's top-eight reduction on local synthetic captures.

Little-endian header (rows, columns, bytes per scalar), then row-major data.
Reads only explicitly supplied paths. No model, network or GPU required.
"""
import argparse
import json
from pathlib import Path
import struct


def tensor(path, rows, cols, width):
    import numpy as np
    size = rows * cols * width
    with Path(path).open('rb') as f:
        if f.read(12) != struct.pack('<iii', rows, cols, width):
            raise ValueError('unexpected capture dimensions or dtype')
        data = f.read(size + 1)
    if len(data) != size:
        raise ValueError('truncated or trailing capture bytes')
    if width == 2:
        x = (np.frombuffer(data, '<u2').astype('<u4') << 16).view('<f4')
    else:
        x = np.frombuffer(data, '<f4')
    if not np.isfinite(x).all():
        raise ValueError('non-finite input')
    return x.reshape(rows, cols)


def bf16(x):
    """Round finite FP32 to nearest even BF16 and widen to FP32."""
    import numpy as np
    u = np.asarray(x, dtype='<f4').view('<u4')
    rounded = u + np.uint32(0x7fff) + ((u >> 16) & 1)
    result = (rounded & np.uint32(0xffff0000)).view('<f4')
    if not np.isfinite(result).all():
        raise ValueError('non-finite result')
    return result


def reduce8(down, weights, *, narrow_weights=False, narrow_sums=False):
    """The native path rounds each FP32 product, then adds in slot order."""
    import numpy as np
    if (down.ndim != 3 or down.shape[1] != 8 or weights.shape != down.shape[:2]
            or down.dtype != np.float32 or weights.dtype != np.float32):
        raise ValueError('expected float32 [rows,8,hidden] and [rows,8]')
    if not np.isfinite(down).all() or not np.isfinite(weights).all():
        raise ValueError('non-finite input')
    weights = bf16(weights) if narrow_weights else weights
    with np.errstate(over='raise', invalid='raise'):
        total = np.zeros_like(down[:, 0, :])
        for slot in range(8):
            product = down[:, slot, :] * weights[:, slot, None]
            total = bf16(total + bf16(product)) if narrow_sums else total + product
    return bf16(total)


def replay(rows, down, weights, target):
    if not 2 <= rows <= 128:
        raise ValueError('expected 2 to 128 rows')
    d = tensor(down, rows * 8, 2048, 2).reshape(rows, 8, 2048)
    w = tensor(weights, rows, 8, 4)
    y = tensor(target, rows, 2048, 2)
    stats = {'values': int(y.size)}
    for name, nw, ns in [('native_order', False, False), ('bf16_weights', True, False),
                         ('bf16_steps', False, True), ('bf16_both', True, True)]:
        out = reduce8(d, w, narrow_weights=nw, narrow_sums=ns)
        stats[name] = int((out != y).sum())
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=int)
    for name in ('down', 'weights', 'target'):
        parser.add_argument(name, type=Path)
    print(json.dumps(replay(**vars(parser.parse_args())), sort_keys=True))
