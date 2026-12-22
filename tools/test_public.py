"""CPU-only regression tests. No server, external data or network."""
import collections
import tempfile
import unittest
from pathlib import Path

import assets
import bench
import serve
from verify_results import inputs


class PublicBuild(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(inputs("core"), inputs("full")[:187])
        self.assertEqual(len(inputs("prefix")), 22)
        counts = collections.Counter(x[0] for x in bench.schedule("full"))
        self.assertEqual([counts[k] for k in ("timed", "fresh", "code", "tool", "extra")],
                         [48, 12, 6, 3, 6])

    def test_profiles(self):
        for profile in ("stock", "tune28", "daily", "replay"):
            flags, env = serve.command(profile, 18500, 262144)
            self.assertEqual(flags[-4:], ["--host", "127.0.0.1", "--port", "18500"])
            self.assertEqual(env["S500_EXTRA_CHECKPOINT"], str(int(profile == "daily")))
            self.assertEqual("NET23" in env, profile != "stock")
            self.assertEqual(env.get("ORDER23"), "2"*193 if profile == "replay" else None)
            self.assertEqual(flags[flags.index("--draft-tokens")+1], "7")
        plain, _ = serve.command("stock", 18500, 32768, False, False)
        self.assertEqual(plain[plain.index("--drafter")+1], "none")
        self.assertNotIn("--drafter-path", plain)
        self.assertNotIn("--max-images", plain)
        with self.assertRaises(ValueError):
            serve.command("daily", 18500, 32768, draft=False)
        with self.assertRaises(ValueError):
            serve.command("stock", 18500, 0)

    def test_asset_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "soft.bin"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                assets.verify(path, path.name)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_q6_k(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("Install NumPy for Q6_K test")
        import rows
        raw = np.zeros((8, 210), dtype=np.uint8)
        raw[:, :128] = 0x21
        raw[:, 128:192] = 0b11100100
        raw[:, 192:208] = 1
        raw[:, 208:] = [0, 60]  # little-endian FP16 1.0
        expected = np.tile(np.repeat([-31, -15, 2, 18], 32), 16)
        np.testing.assert_array_equal(rows.unpack(raw)[0], expected)


if __name__ == "__main__":
    unittest.main()
