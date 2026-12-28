import struct
import tempfile
import unittest
from pathlib import Path

from riemann_replay import bf16, reduce8, replay

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'optional NumPy needed for CPU tensor replay')
class ExpertReplay(unittest.TestCase):
    def test_ties(self):
        x = np.array([1 + 1/256, 1 + 3/256, -1 - 3/256], dtype=np.float32)
        np.testing.assert_array_equal(bf16(x), [1, 1 + 1/64, -1 - 1/64])

    def test_small_contributions(self):
        x = np.array([1] + [1/512]*7, dtype=np.float32).reshape(1, 8, 1)
        w = np.full((1, 8), 1/8, dtype=np.float32)
        self.assertEqual(reduce8(x, w).item(), (1 + 1/64)/8)
        self.assertEqual(reduce8(x, w, narrow_sums=True).item(), 1/8)
        with self.assertRaises(ValueError):
            reduce8(x, w[:, :7])
        w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            reduce8(x, w)

    def test_capture_validation(self):
        with tempfile.TemporaryDirectory() as td:
            d, w, y = [Path(td)/k for k in ('down', 'weights', 'target')]
            def ones(f, rows):
                f.write_bytes(struct.pack('<iii', rows, 2048, 2) +
                              struct.pack('<H', 0x3f80) * (rows * 2048))
            ones(d, 16)
            ones(y, 2)
            w.write_bytes(struct.pack('<iii', 2, 8, 4) + struct.pack('<f', 0.125)*16)
            self.assertEqual(replay(2, d, w, y)['native_order'], 0)
            original = y.read_bytes()
            for bad in [original[:-1], original + b'x', bytes(12), b'']:
                y.write_bytes(bad)
                with self.assertRaises(ValueError):
                    replay(2, d, w, y)
            with self.assertRaises(ValueError):
                replay(129, d, w, y)
