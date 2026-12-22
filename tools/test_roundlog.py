"""CPU-only tests for roundlog on synthetic engine log lines."""
import contextlib
import io
import json
import math
import struct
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


def dist(**change):
    """A root distribution with a filtered third token."""
    d = dict(v=1, req=1, round=0, seed=17, ctr=0, sampler="race", temperature=0.8, token=7,
             id=[7, 3, 9], logit=[25.5, 21.375, 18.25], prob=[.9, .1, 0.0], node_tok=[9, 7],
             node_par=[-1, 0], node_dep=[0, 1], cand=list(range(16)) * 2, q=[.05] * 32)
    d.update(change)
    return d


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

    def test_stop_reasons(self):
        r = rounds()
        # Round 0 stops at node 1, which has verified child 3. Round 1 stops at a token outside the list.
        self.assertEqual(roundlog.summarize([r])["stops"],
                         {4: {"not offered": 1}, 8: {"absent from list": 1}})
        _, tree, _ = next(roundlog.nodes(r))
        self.assertEqual(roundlog.stop_reason(r, 0, tree, [2]), 2)    # node 6 below 2 was not verified
        self.assertEqual(roundlog.stop_reason(rounds(acc=[2, 2, 15, 0]), 0, tree, [1, 3]), 3)
        self.assertIsNone(roundlog.stop_reason(rounds(term=[1, 0, 0, 1]), 0, tree, [1]))
        self.assertEqual(roundlog.summarize([rounds(temperature=0, u=[], prob=[])])["stops"], {})

    def test_race_request(self):
        r = rounds(sampler="race", ze_rank=1, ze_beta=.25, ze_qtemp=.8, ze_scorer="raw", width=4, u=[])
        self.assertTrue(roundlog.valid_rounds(r))
        self.assertFalse(roundlog.valid_rounds(rounds(sampler="race")))
        self.assertEqual(roundlog.draws(r, 0), [])

    def test_race_reference(self):
        # Bit patterns printed by tests/cpu/ze.cpp.
        def bits(x):
            return struct.unpack("<I", struct.pack("<f", x))[0]
        for (seed, position, token), e, score in (((17, 0, 0), 0x3fb926a0, 0x41d2cc00),
                                                  ((17, 3, 248000), 0x402e81f4, 0x41cdb9ae),
                                                  ((123456789, 1000, 42), 0x3f7ab603, 0x41d5eac1)):
            x = roundlog.exponential(seed, position, token)
            self.assertEqual(bits(x), e)
            self.assertEqual(bits(roundlog.f32(roundlog.f32(21.375 * 1.25) - roundlog.log_pos(x))), score)
        # E is an Exp(1) variate.
        mean = sum(roundlog.exponential(5, 0, i) for i in range(20000)) / 20000
        self.assertAlmostEqual(mean, 1, delta=.03)

    def test_replay(self):
        good = dist(token=roundlog.race_scores(dist(), 17)[0][1])
        other = 7 if good["token"] == 3 else 3
        r = roundlog.ze_replay([good, dist(token=other, round=5), dist(sampler="cdf", token=9)])
        self.assertEqual((r["rounds"], r["race"]), (3, 2))
        self.assertEqual(r["wrong"], [(1, 5, other, good["token"])])
        # Filtered tokens never win, equal scores go to the smaller id.
        self.assertNotIn(9, [i for _, i in roundlog.race_scores(dist(), 17)])
        for name in ("ordinary", "ZE, q as is", "ZE, q at request T"):
            self.assertLessEqual(r["hits"][name, 1], r["hits"][name, 3])
        path = self.write(("HFDIST", good), ("HFDIST", dist(q=[1])), "HFDIST {}\n")
        data, bad = roundlog.read(path)
        self.assertEqual((len(data["HFDIST"]), bad), (1, 2))
        for lines, code in (([("HFDIST", good)], 0), ([("HFDIST", dist(token=other))], 1), ([], 1)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(roundlog.main([str(self.write(*lines)), "--ze-replay"]), code)
            self.assertIn("[ze-replay]", out.getvalue())

    def test_plain_and_greedy_records(self):
        plain = dist(path="plain", at=1, temperature=0, node_tok=[], node_par=[], node_dep=[], cand=[], q=[])
        log = rounds(out=[1, 2])
        path = self.write(("HFDIST", plain), ("HFDIST", dist(path="tree", at=4)),
                          ("HFDIST", dist(path="other")), ("HFDIST", dist(at="1")), ("HFROUNDS", log))
        data, bad = roundlog.read(path)
        self.assertEqual((data["HFDIST"][0], len(data["HFDIST"]), bad), (plain, 2, 2))
        self.assertEqual(data["HFROUNDS"], [log])
        r = roundlog.ze_replay([plain])
        self.assertEqual((r["rounds"], r["race"], r["wrong"], r["hits"]), (0, 0, [], {}))
        # A sampled one-row step has a draw to check and no drafter list to rank.
        d = dict(plain, temperature=.8)
        d["token"] = roundlog.race_scores(d, d["seed"])[0][1]
        r = roundlog.ze_replay([d])
        self.assertEqual((r["race"], r["wrong"], r["samples"]), (1, [], 0))

    def test_tree_check(self):
        # Two lists are known, the root and its best child. The third node comes from the lists too.
        q = [(16 - i) / 136 for i in range(16)]
        phi = roundlog.log_phi(range(16), q, 17, 0, .25, 1.0)
        self.assertAlmostEqual(sum(math.exp(x) for x in phi), 1)
        first = max(range(16), key=lambda i: phi[i])
        d = dist(node_tok=[9, first], cand=list(range(16)) * 2, q=q * 2)
        below = roundlog.log_phi(range(16), q, 17, 1, .25, 1.0)
        options = [(x, 0, i) for i, x in enumerate(phi) if i != first]
        options += [(phi[first] + x, 1, i) for i, x in enumerate(below)]
        _, par, tok = max(options)
        built = [dict(tok=first, par=0), dict(tok=tok, par=par)] + [dict(tok=-1, par=0)] * 5
        r = rounds(sampler="race", ze_rank=1, ze_beta=.25, ze_qtemp=1.0, u=[])
        self.assertEqual(roundlog.tree_check(d, r, built), (2, None))
        built[1] = dict(tok=tok, par=1 - par)
        self.assertEqual(roundlog.tree_check(d, r, built)[0], 2)
        self.assertIsNotNone(roundlog.tree_check(d, r, built)[1])

    def test_equal_drafter_hits_first(self):
        d = dist(id=list(range(16)), logit=[16 - .5 * i for i in range(16)], temperature=1.0)
        w = [math.exp(z) for z in d["logit"]]
        d["prob"] = [x / sum(w) for x in w]
        d["q"] = d["prob"] * 2
        r = roundlog.ze_replay([d])
        self.assertEqual(r["hits"]["ZE, q as is", 1], 1)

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
