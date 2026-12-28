"""Offline controls for the split-K experiment."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import sm86_audit as audit
import sm86_fe
import sm86_names


class Controls(unittest.TestCase):
    def test_reject_different_source(self):
        for arm in ('base', 'control', 'cutlass'):
            with self.assertRaises(ValueError):
                sm86_names.variant(b'changed', arm)

    def test_normalize_symbols(self):
        prefix = '_7_s8tc_cu_3cb5a28f'
        suffix = 'ILNS_7weights11DenseFormatE29E'
        base = prefix + '23' + audit.KERNEL
        for arm in ('control', 'cutlass'):
            candidate = prefix + '31' + audit.KERNEL + '_' + arm
            self.assertEqual(audit.canonical(candidate + suffix), audit.canonical(base + suffix))
            self.assertNotEqual(audit.canonical(candidate + suffix), audit.canonical(base + suffix + 'b'))
        with self.assertRaises(ValueError):
            audit.canonical('bad symbol')

    def test_compiler_data(self):
        log = ("Compiling entry function 'demo' for 'sm_86'\n"
               "8 bytes stack frame, 4 bytes spill stores, 8 bytes spill loads\n"
               "Used 64 registers, used 1 barriers, 2048 bytes smem\n")
        self.assertEqual(audit.resources(log)['demo'],
                         dict(regs=64, barriers=1, shared=2048, stack=8, stores=4, loads=8))
        for bad in ('', log + log, log.split('Used')[0]):
            with self.assertRaises(ValueError):
                audit.resources(bad)

    def test_missing_arm(self):
        with self.assertRaises(ValueError):
            audit.compare(dict(base={'a': {}}, control={}, cutlass={}))

    def test_profile_preserves_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'fe'
            sm86_fe.prepare(dest)
            for filename, changes in sm86_fe.EDITS.items():
                text = (dest / ('fe_' + filename)).read_text()
                compile(text, filename, 'exec')
                for old, new in reversed(changes):
                    text = text.replace(new, old)
                self.assertEqual(text, (sm86_fe.ROOT / filename).read_text())
            with self.assertRaises(FileExistsError):
                sm86_fe.prepare(dest)
            with patch.dict(sm86_fe.PINS, {'lane134.py': 'invalid'}):
                with self.assertRaises(ValueError):
                    sm86_fe.prepare(Path(tmp) / 'wrong')


if __name__ == '__main__':
    unittest.main()
