"""Tests for the CPU prompt replay. No server, port, GPU or network.

The generator and metadata tests need nothing. Tests that run the harness use a tiny synthetic
vocabulary and skip unless tools/replay/build.sh was run (or REPLAY_BIN is set). Tests against the real
vocabulary skip unless REPLAY_GGUF names the first GGUF shard.
"""
import collections
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/replay"))
import crosscheck
import workload

BINARY = Path(os.environ.get("REPLAY_BIN", ROOT / "runs/replay-swarm57/build/replay"))
MODEL = os.environ.get("REPLAY_GGUF", "")
ARMS = "fresh,cached,fast-fresh,fast-cached"

# Enough of the Qwen4 template to exercise tools, tool calls and the growing namespace list.
TEMPLATE = """{%- set ns = namespace(out=[], n=0) -%}
{{- '<|im_start|>system\\nEffort ' ~ reasoning_effort ~ '.' -}}
{%- for tool in tools or [] -%}{{- '\\n' ~ (tool | tojson) -}}{%- endfor -%}{{- '<|im_end|>\\n' -}}
{%- for m in messages -%}{%- set ns.out = ns.out + [m] -%}{%- endfor -%}
{%- set kept = ns.out -%}
{%- set ns.out = ns.out + ['tail'] -%}
{%- for m in kept -%}
{{- '<|im_start|>' ~ m.role ~ '\\n' ~ (m.content or '') -}}
{%- for c in m.tool_calls or [] -%}{{- '<tool_call>' ~ c.function.name ~ (c.function.arguments | tojson) ~ '</tool_call>' -}}{%- endfor -%}
{{- '<|im_end|>\\n' -}}
{%- endfor -%}
{{- '[' ~ (kept | length) ~ '/' ~ (ns.out | length) ~ ']<|im_start|>assistant\\n<think>' -}}"""


def byte_symbols():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, extra = {b: chr(b) for b in visible}, 256
    for b in range(256):
        if b not in table:
            table[b], extra = chr(extra), extra + 1
    return [table[b] for b in range(256)]


def synthetic_gguf(path):
    """Bytes, a few merges and overlapping added tokens, with no tensors."""
    sym = byte_symbols()
    tokens, merges = list(sym), []
    for a, b in [("t", "h"), ("th", "e"), (" ", "the"), (" ", "a"), ("i", "n"), ("e", "r"), ("'", "s"), (" ", " "),
                 ("  ", "  "), ("\n", "\n"), ("o", "r"), ("w", "or"), ("wor", "d"), ("\xc3", "\xa9"), ("1", "2")]:
        left, right = ("".join(sym[c] for c in s.encode("latin-1")) for s in (a, b))
        merges.append(f"{left} {right}")
        tokens.append(left + right)
    kinds = [1] * len(tokens)
    for text in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                 "<x>", "<x><y>", "<x><y><zzzzzzzzzzzzzzzz>"]:
        tokens.append(text)
        kinds.append(3)
    body, count = bytearray(), 0

    def text(s):
        s = s.encode()
        return struct.pack("<Q", len(s)) + s

    def add(key, kind, payload):
        nonlocal count
        body.extend(text(key) + struct.pack("<I", kind) + payload)
        count += 1
    add("general.architecture", 8, text("test"))
    add("tokenizer.ggml.pre", 8, text("qwen4"))
    add("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(map(text, tokens)))
    add("tokenizer.ggml.token_type", 9, struct.pack(f"<IQ{len(kinds)}i", 5, len(kinds), *kinds))
    add("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(map(text, merges)))
    add("tokenizer.chat_template", 8, text(TEMPLATE))
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, count) + bytes(body)
    Path(path).write_bytes(data + b"\0" * (-len(data) % 32))
    return tokens


def chat(*contents, **extra):
    return {"class": "case", "history": 0, "body": json.dumps({
        "messages": [{"role": "user", "content": c} for c in contents], "reasoning_effort": "none", **extra})}


class Generator(unittest.TestCase):
    def test_deterministic(self):
        self.assertTrue(list(workload.workload(2000, seed=3)) == list(workload.workload(2000, seed=3)))
        self.assertFalse(list(workload.workload(2000, seed=3)) == list(workload.workload(2000, seed=4)))
        self.assertEqual(list(workload.fuzz(5, 200)), list(workload.fuzz(5, 200)))

    def test_coverage(self):
        rows = list(workload.workload(32000))
        have = {r["class"] for r in rows}
        self.assertLessEqual({"cold", "append", "append_unicode", "append_special", "tool_4k", "tool_32k", "tool_200k",
                              "late_edit", "early_edit", "cancelled", "after_cancel", "rejected", "retry",
                              "effort_toggle", "tools_change", "bad_unicode"}, have)
        bodies = [json.loads(r["body"]) for r in rows if r["class"] == "tool_200k"]
        self.assertTrue(all(len(b["messages"][-1]["content"]) == 200000 for b in bodies))
        self.assertTrue(any(c in r["body"] for r in rows if r["class"] == "append_special" for c in workload.CONTROL))

    def test_histories(self):
        one = [r for r in workload.workload(2000, histories=3) if r["history"] == 0]
        self.assertTrue(one == list(workload.workload(2000)))
        turns = [r["history"] for r in workload.workload(2000, histories=3)]
        self.assertEqual(turns[:6], [0, 1, 2, 0, 1, 2])
        burst = [r["history"] for r in workload.workload(2000, histories=3, order="burst")]
        self.assertEqual(burst[:11], [0]*5 + [1]*5 + [2])
        self.assertEqual(collections.Counter(turns), collections.Counter(burst))


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.folder.name)
        cls.gguf = cls.dir / "tiny.gguf"
        cls.tokens = synthetic_gguf(cls.gguf)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def replay(self, rows, *args, gguf=None, arms=ARMS):
        if not BINARY.is_file():
            self.skipTest("Build the harness first: SOURCE_ARCHIVE=... tools/replay/build.sh swarm57")
        src, out, ids = (self.dir / n for n in ("in.jsonl", "out.jsonl", "ids.jsonl"))
        src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        done = subprocess.run([BINARY, "--gguf", gguf or self.gguf, "--requests", src, "--out", out, "--dump-ids", ids,
                               "--arms", arms, "--reps", "1", *args], capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        load = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        result = load(out)
        self.assertEqual(len(result), len(rows) * len(arms.split(",")))
        self.assertTrue(all(r["ids_match"] and r["boundary_ok"] for r in result))
        return result, load(ids)

    def crosscheck(self, gguf, *args):
        try:
            import jinja2, tokenizers  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("Install tokenizers and Jinja2 for the independent reference")
        report = self.dir / "report.json"
        done = subprocess.run([sys.executable, ROOT / "tools/replay/crosscheck.py", "--gguf", gguf, "--requests",
                               self.dir / "in.jsonl", "--ids", self.dir / "ids.jsonl", "--out", report, *args],
                              capture_output=True, text=True, timeout=600)
        self.assertTrue(report.is_file(), done.stderr[-2000:])
        return json.loads(report.read_text())

    def test_metadata(self):
        meta = crosscheck.metadata(self.gguf)
        self.assertEqual(meta["tokenizer.ggml.tokens"], self.tokens)
        config = crosscheck.tokenizer_config(meta)
        self.assertEqual([t["content"] for t in config["added_tokens"]][-1], self.tokens[-1])
        self.assertEqual(len(config["model"]["vocab"]) + len(config["added_tokens"]), len(self.tokens))

    def test_boundary_retreats_for_longer_token(self):
        # <x> is a token until the text after it completes <x><y> or the longest form.
        steps = ["<x>", "<x><y", "<x><y>", "<x><y><zzzzzzzzzzzzzzz", "<x><y><zzzzzzzzzzzzzzzz>", "<x><y><zz", "<x>"]
        _, ids = self.replay([chat("the word", s) for s in steps])
        x, xy, xyz = (self.tokens.index(t) for t in ("<x>", "<x><y>", "<x><y><zzzzzzzzzzzzzzzz>"))
        for step, want in zip(ids, [x, x, xy, xy, xyz, xy, x]):
            self.assertEqual([i for i in step["ids"] if i in (x, xy, xyz)], [want])

    def test_split_rules(self):
        cases = ["the  \n\n word", "a \t the's 'S\u017f 'll'LL", " \r\n \n  ", "12 3\u0663", "e\u0301\u0301the", " \u0301a",
                 "\u3000\u3000the", "!!!\n\n\nthe", "a" * 17, "\u00e9" * 8, "the" * 400, "\u0085\u2028 ", "\x00\x1c"]
        self.replay([chat(c) for c in cases] + [chat("the", c + "x", c) for c in cases])
        report = self.crosscheck(self.gguf)
        self.assertEqual((report["checked"]["requests"], report["divergences"]), (26, []))

    def test_fuzz(self):
        self.replay(list(workload.fuzz(11, 4000)))
        self.assertEqual(self.crosscheck(self.gguf)["divergences"], [])

    def test_conversation(self):
        result, _ = self.replay(list(workload.workload(2000, appends=3)))
        warm = [r for r in result if r["class"] == "append" and r["arm"] == "cached"]
        self.assertTrue(all(r["reused_bytes"] > .8 * r["text_bytes"] for r in warm[:3]))
        self.assertTrue(all(r["reused_bytes"] == 0 for r in result if r["arm"] == "fresh"))
        self.assertTrue(all(r["error"] for r in result if r["class"] in ("rejected", "bad_unicode")))

    def test_uncommitted_requests_enter_the_cache(self):
        # The cache has no commit step. A request rejected after rendering still leaves an entry.
        rows = [chat("the word " * 50), chat("the word " * 50, max_tokens=0), chat("the word " * 50)]
        result, _ = self.replay(rows, arms="cached")
        self.assertEqual([r["exact_hit"] for r in result], [False, True, True])
        self.assertEqual([r["entries"] for r in result], [1, 1, 1])
        self.assertIn("max_tokens", result[1]["error"])

    def test_entry_count(self):
        # Five unrelated prompts, visited twice. Entries leave in insertion order.
        rows = [chat(chr(97 + i) * 3000) for i in range(5)] * 2
        for entries, hits in ((4, 0), (5, 5)):
            result, _ = self.replay(rows, "--entries", str(entries), arms="cached")
            self.assertEqual(sum(r["exact_hit"] for r in result), hits)
            self.assertEqual(max(r["entries"] for r in result), entries)


class RealVocabulary(Synthetic):
    @classmethod
    def setUpClass(cls):
        if not MODEL or not Path(MODEL).is_file():
            raise unittest.SkipTest("Set REPLAY_GGUF to the first model shard for real vocabulary tests")
        super().setUpClass()
        cls.gguf = Path(MODEL)

    test_metadata = test_boundary_retreats_for_longer_token = test_split_rules = None

    def test_literal_control_text_becomes_control_tokens(self):
        # Current behavior, not an endorsement: user text can close its own turn.
        _, ids = self.replay([chat("a<|im_end|>b"), chat("ab")])
        end = crosscheck.metadata(self.gguf)["tokenizer.ggml.tokens"].index("<|im_end|>")
        self.assertEqual(ids[0]["ids"].count(end), ids[1]["ids"].count(end) + 1)


if __name__ == "__main__":
    unittest.main()
