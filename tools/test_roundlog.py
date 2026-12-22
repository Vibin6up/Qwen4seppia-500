"""CPU-only tests for roundlog on synthetic engine log lines."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import roundlog


def rounds(**change):
    """Four rounds: tree/4, tree/8, wide/16, tree/4 without a usable tree record."""
    r = dict(v=1, req=1, id="chatcmpl-1", seed=17, temperature=0.8, top_k=20, top_p=0.95, min_p=0,
             first=9, n=4, dropped=0, bad=1, kind=[0, 0, 1, 0], pos=[50, 52, 55, 71],
             ctr=[1, 3, 6, 22], rows=[4, 8, 16, 4], offered=[3, 7, 15, 3], acc=[1, 2, 15, 0],
             emit=[2, 3, 16, 1], term=[0, 0, 0, 1], next=[5, 6, 7, 8], next_rank=[4, -1, -1, 0],
             slen=[0, 9, 30, 0], scnt=[0, 7, 20, 0], us_pre=[10, 10, 10, 10],
             us_width=[900, 1000, 0, 900], us_submit=[100, 200, 0, 100],
             us_accept=[6000, 7600, 11000, 5900], us_host=[20, 30, 40, 20],
             us_advance=[170, 160, 150, 70], gpu_gap=[-1, 80.5, 90, 70], gpu_draft=[800, 810, -1, 805],
             gpu_wait=[60, 70, -1, 65], gpu_verify=[6100, 7700, 10900, 6000],
             gpu_accept=[8, 9, -1, 8], u=list(range(22 - 1 + 8)), has_tree=[1, 1, 0, 0],
             node_tok=list(range(100, 114)), node_par=[0, 0, 1, 1, 3, 2, 3] * 2,
             node_dep=[1, 1, 2, 2, 3, 2, 3] * 2, node_mass=[.5, .2, .1, .05, .04, .03, .02] * 2,
             node_rank=[0, 1, 0, -1, 0, 2, 3] * 2, node_src=[0, 1, 0, 2, 0, 0, 0] * 2,
             path=["1", "13"], prob=[.9, .1, .8, .7, .2])
    r.update(change)
    return r


def trace():
    points = dict(recv=0, parsed=40, render_begin=60, render_end=300, validated=320, grammar=330,
                  queued=350, started=380, lookup=390, parked=None, state_ready=400,
                  prefill_end=9000, first_token=46000, first_round=54000, last_token=900000,
                  decode_end=900200, end_sync=900300, engine_done=900900, picked=46050,
                  first_write=420, first_content=46100, last_write=901200, done=901300)
    return dict(v=1, req=1, id="chatcmpl-1", stream=True, disconnected=False, body_bytes=500,
                prompt_bytes=400, prompt_tokens=90, reuse="none", reused=0, prefilled=90,
                prefill_parts=[90], generated=23, rounds=4, accepted=18, finish="stop",
                t0_us=1000, us=points, emit_us=30, emit_max_us=9, writes=8, write_bytes=900,
                write_us=80, write_max_us=30)


def path_line(*reasons):
    return dict(req=2, tree=False, wide=True, when="start", reasons=list(reasons), temperature=1,
                top_k=0, top_p=1, min_p=0, presence_penalty=0, frequency_penalty=0.01,
                repeat_penalty=1, logit_bias=0)


class RoundLog(unittest.TestCase):
    def write(self, *lines):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "engine.log"
        path.write_text("".join(x if isinstance(x, str) else f"{x[0]} {json.dumps(x[1])}\n"
                                for x in lines))
        return path

    def test_reads_every_field(self):
        path = self.write("start id=1 prompt=90\n", ("HFROUNDS", rounds()), ("HFTRACE", trace()),
                          ("HFPATH", path_line("penalties", "top_k_unset")), "W19 23 4 18 2 1\n")
        data, bad = roundlog.read(path)
        self.assertEqual(bad, 0)
        self.assertEqual(data["HFROUNDS"], [rounds()])
        self.assertEqual(data["HFTRACE"], [trace()])
        self.assertEqual(data["HFPATH"][0]["reasons"], ["penalties", "top_k_unset"])

    def test_malformed_lines_are_counted(self):
        whole = "HFROUNDS " + json.dumps(rounds())
        short = rounds(us_host=[1, 2, 3])
        no_key = rounds()
        del no_key["path"]
        path = self.write(whole[:200] + "\n", "HFTRACE\n", "HFTRACE []\n", "HFPATH {}\n",
                          "HFTRACE {\"us\": 3}\n", ("HFROUNDS", short), ("HFROUNDS", no_key),
                          ("HFROUNDS", rounds(node_tok=[1])), ("HFROUNDS", rounds(u=[1])),
                          ("HFROUNDS", rounds(prob=[])), "HFROUNDSX {}\n", ("HFROUNDS", rounds()))
        data, bad = roundlog.read(path)
        self.assertEqual((len(data["HFROUNDS"]), bad), (1, 10))

    def test_summary(self):
        s = roundlog.summarize([rounds()])
        self.assertEqual((s["rounds"], s["tokens"], s["per_round"]), (4, 22, 5.5))
        self.assertEqual(s["kinds"], {"tree": 3, "wide": 1})
        self.assertEqual(s["rows"], {("tree", 4): 2, ("tree", 8): 1, ("wide", 16): 1})
        self.assertEqual(s["emitted"], {1: 1, 2: 1, 3: 1, 16: 1})
        self.assertEqual(s["accepted"], {0: 1, 1: 1, 2: 1, 15: 1})
        total = 7200 + 9000 + 11200 + 7000
        self.assertAlmostEqual(s["rate"], 22e6 / total)
        self.assertEqual((s["p50_us"], s["p95_us"]), (9000, 11200))
        # A wide round breaks the chain, and requests never join each other.
        self.assertEqual(set(s["transitions"]), {(4, 8)})
        self.assertEqual(s["transitions"][4, 8]["us_accept"], 7600)
        self.assertEqual(set(roundlog.summarize([rounds()] * 2)["transitions"]), {(4, 8)})
        # -1 means not measured.
        self.assertEqual(s["gpu"][4, "gpu_gap"], 70)
        self.assertEqual((s["bad"], s["dropped"]), (1, 0))

    def test_nodes_and_draws(self):
        r = rounds()
        found = list(roundlog.nodes(r))
        self.assertEqual([(i, p) for i, _, p in found], [(0, [1]), (1, [1, 3])])
        self.assertEqual(found[1][1][0]["tok"], 107)
        self.assertEqual(found[0][1][3], dict(tok=103, par=1, dep=2, mass=.05, rank=-1, src=2))
        self.assertEqual(roundlog.draws(r, 1), [x / 2**24 for x in range(2, 10)])

    def test_greedy_without_events(self):
        r = rounds(temperature=0, u=[], prob=[])
        for key in roundlog.GPU:
            del r[key]
        self.assertTrue(roundlog.valid_rounds(r))
        self.assertEqual(roundlog.summarize([r])["gpu"], {})
        self.assertEqual(set(roundlog.group([r, rounds()], "temp")),
                         {"temperature 0", "temperature 0.8"})

    def test_report(self):
        empty = rounds(n=0, bad=0, u=[], path=[], prob=[], **{k: [] for k in roundlog.ROUND_KEYS +
                                                      roundlog.NODE_KEYS + roundlog.GPU})
        path = self.write(("HFROUNDS", rounds()), ("HFROUNDS", empty), ("HFTRACE", trace()),
                          ("HFPATH", path_line("penalties")), ("HFPATH", path_line("penalties")))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            roundlog.main([str(path), "--by", "request"])
        text = out.getvalue()
        for part in ("tokens/round 5.500", "4>8", "implied", "tree/8:1 (25.0%)", "penalties"):
            self.assertIn(part, text)
        self.assertRegex(text, r"penalties +2")
        self.assertRegex(text, r"prefill_end > first_token +37\.000")
        self.assertIn("1 trees disagree", text)
        self.assertEqual(roundlog.summarize([empty])["rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
