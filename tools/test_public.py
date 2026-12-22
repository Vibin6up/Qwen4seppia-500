"""CPU-only regression tests. No server, external data or network."""
import collections
import re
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
        for profile in ("stock", "tune28", "daily", "fable", "replay"):
            flags, env = serve.command(profile, 18500, 262144)
            self.assertEqual(flags[-4:], ["--host", "127.0.0.1", "--port", "18500"])
            self.assertEqual(env["S500_EXTRA_CHECKPOINT"], str(int(profile in ("daily", "fable"))))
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
        # fable differs from daily in the binary and in one switch: the paired kernel. Same flags.
        daily, fable = serve.command("daily", 18500, 262144), serve.command("fable", 18500, 262144)
        self.assertEqual(daily[0][1:], fable[0][1:])
        self.assertEqual(dict(daily[1], HF_K_HCPAIR="1"), fable[1])
        self.assertNotIn("HF_K_HCPAIR", daily[1])
        # wide verification is opt-in, and only for the build that has its repairs.
        wide = serve.command("fable", 18500, 262144, wide=True)
        self.assertNotIn("--draft-tokens", wide[0])
        self.assertEqual([x for x in fable[0] if x not in ("--draft-tokens", "7")], wide[0])
        self.assertEqual(wide[1], fable[1])
        for profile in ("stock", "tune28", "daily", "replay"):
            with self.assertRaises(ValueError):
                serve.command(profile, 18500, 262144, wide=True)
        # The profile name does not prove the binary has the repairs: the source beside the build must.
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "runs" / "some" / "build" / "seppia"
            self.assertFalse(serve.wide_ready(exe))
            spec = exe.parent.parent / "source" / "src" / "models" / "qwen4" / "spec.cpp"
            spec.parent.mkdir(parents=True)
            spec.write_text("// an older tree\n")
            self.assertFalse(serve.wide_ready(exe))
            spec.write_text("// " + serve.WIDE_MARK + "\n")
            self.assertTrue(serve.wide_ready(exe))
        self.assertEqual(Path(fable[0][0]).parts[-3:], ("fable", "build", "seppia"))
        named = serve.command("daily", 18500, 262144, build="daily-r")[0][0]
        self.assertEqual(Path(named).parts[-3:], ("daily-r", "build", "seppia"))

    def test_patch_series(self):
        # The published profiles keep their original series. Every number names exactly one patch.
        root = Path(__file__).resolve().parents[1]
        text = (root / "tools" / "build.sh").read_text()
        series = {name: numbers.split() for name, numbers in
                  re.findall(r"^\s+(\w+)\) series=\(([\d ]*)\) ;;$", text, re.M)}
        self.assertEqual({k: series[k] for k in ("stock", "replay", "tune28", "daily")},
                         dict(stock=[], replay=["01", "02"], tune28=["01", "02", "04"],
                              daily=["01", "02", "03", "04"]))
        self.assertEqual(series["fable"][:4], series["daily"])
        self.assertGreater(len(series["fable"]), 4)
        for number in sorted(set(sum(series.values(), []))):
            self.assertEqual(len(list((root / "patches").glob(number + "-*.patch"))), 1, number)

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
