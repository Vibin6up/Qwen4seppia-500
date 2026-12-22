"""Compare Seppia's prompt ids with an independent render (Jinja2) and encoder (Hugging Face tokenizers).

The reference is built from GGUF metadata alone. Pass --tokenizer-json to use a published file instead
and confirm that both describe the same vocabulary. Never reads tensors.
"""
import argparse
import collections
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
         r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def metadata(path, prefix="tokenizer."):
    """GGUF key/value pairs whose key starts with prefix."""
    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def num(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def text():
            return f.read(num("Q")).decode()

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                inner, n = num("I"), num("Q")
                if inner in (8, 9):
                    return [value(inner) for _ in range(n)]
                fmt = f"<{n}{scalars[inner]}"
                return list(struct.unpack(fmt, f.read(struct.calcsize(fmt))))
            return num(scalars[kind])

        if f.read(4) != b"GGUF" or num("I") not in (2, 3):
            raise ValueError("not a GGUF v2 or v3 file")
        num("Q")
        out = {}
        for _ in range(num("Q")):
            key = text()
            item = value(num("I"))
            if key.startswith(prefix):
                out[key] = item
        return out


def tokenizer_config(meta):
    """tokenizer.json content equivalent to the GGUF tokenizer metadata."""
    tokens, kinds = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": k != 4} for i, (t, k) in enumerate(zip(tokens, kinds)) if k in (3, 4, 5)]
    skip = {a["id"] for a in added}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                      "vocab": {t: i for i, t in enumerate(tokens) if i not in skip},
                      "merges": [m.split(" ") for m in meta["tokenizer.ggml.merges"]]}}


def compare_published(meta, path):
    want, got = json.loads(Path(path).read_text(encoding="utf-8")), tokenizer_config(meta)
    pairs = lambda merges: [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
    unused = {a["id"] for a, k in ((a, meta["tokenizer.ggml.token_type"][a["id"]]) for a in got["added_tokens"]) if k == 5}
    key = lambda c, drop=frozenset(): {(a["id"], a["content"]) for a in c["added_tokens"] if a["id"] not in drop}
    return {"vocab_equal": want["model"]["vocab"] == got["model"]["vocab"],
            "merges_equal": pairs(want["model"]["merges"]) == pairs(got["model"]["merges"]),
            "added_equal_without_unused": key(want) == key(got, unused), "gguf_unused_tokens": len(unused),
            "normalizer": want["normalizer"], "split_equal": want["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == SPLIT}


def renderer(template):
    import jinja2.sandbox
    for tag in ("{%- generation -%}", "{%- endgeneration -%}"):
        template = template.replace(tag, "")
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)

    def fail(message):
        raise jinja2.TemplateError(message)
    env.globals["raise_exception"] = fail
    compiled = env.from_string(template)

    def render(body):
        messages = json.loads(json.dumps(body["messages"]))
        for m in messages:
            for call in m.get("tool_calls", []):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        effort = {"none": "off"}.get(body.get("reasoning_effort"), body.get("reasoning_effort", "high"))
        return compiled.render(messages=messages, tools=body.get("tools"), add_generation_prompt=True,
                               enable_thinking=effort != "off", reasoning_effort=effort)
    return render


def random_texts(seed, count):
    """Raw encoder inputs: every assigned plane, whitespace runs, long pieces and control-token fragments."""
    import workload
    rng = random.Random(seed)
    pool = workload.UNICODE + workload.CONTROL + workload.NEAR + workload.WORDS
    space = [" ", "  ", "\n", "\r", "\r\n", "\t", "\x0b", "\x0c", "\x85", "\u00a0", "\u2003", "\u2028", "\u3000", "\x1c", "\u180e"]
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 25)):
            k = rng.random()
            if k < .3:
                parts.append(rng.choice(pool))
            elif k < .55:
                parts.append(rng.choice(space) * rng.randint(1, 4))
            elif k < .75:
                cp = rng.choice([rng.randrange(0x80), rng.randrange(0x3000), rng.randrange(0x20000), rng.randrange(0x110000)])
                parts.append(chr(cp) if not 0xD800 <= cp < 0xE000 else "?")
            elif k < .85:
                parts.append(rng.choice(["'s", "'RE", "'Ve", "'LL", "'d", "'ſ", "''", "'r", "'l"]))
            elif k < .95:
                parts.append("".join(rng.choice("abcXYZ0189_/.-=") for _ in range(rng.randint(1, 40))))
            else:
                parts.append(rng.choice("ab=- é字") * rng.randint(20, 300))
        yield "".join(parts)


def describe(text, got, want):
    """First differing token and the character categories around it."""
    import unicodedata
    i = next((n for n, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    return {"index": i, "seppia": got[i:i + 6], "reference": want[i:i + 6], "text": text if len(text) < 200 else text[:200],
            "unassigned": sorted({f"U+{ord(c):04X}" for c in text if unicodedata.category(c) == "Cn"})[:8]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True)
    p.add_argument("--tokenizer-json", help="published tokenizer.json to validate and use as the reference")
    p.add_argument("--replay", help="replay binary, for raw text fuzzing")
    p.add_argument("--texts", type=int, default=20000)
    p.add_argument("--seed", type=int, default=57)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--requests", nargs="*", default=[], help="workload files")
    p.add_argument("--ids", nargs="*", default=[], help="matching files from replay --dump-ids")
    p.add_argument("--out", required=True, help="JSON report, keep it outside Git")
    a = p.parse_args()
    from tokenizers import Tokenizer
    meta = metadata(a.gguf)
    report = {"divergences": []}
    if a.tokenizer_json:
        report["published"] = compare_published(meta, a.tokenizer_json)
        ref = Tokenizer.from_file(a.tokenizer_json)
    else:
        ref = Tokenizer.from_str(json.dumps(tokenizer_config(meta)))
    encode = lambda text: ref.encode(text, add_special_tokens=False).ids

    checked = collections.Counter()
    render = renderer(meta["tokenizer.chat_template"]) if a.requests else None
    for requests, ids in zip(a.requests, a.ids, strict=True):
        with open(requests, encoding="utf-8") as fr, open(ids, encoding="utf-8") as fi:
            for raw, line in zip(fr, fi, strict=True):
                row, got = json.loads(raw), json.loads(line)
                if got["error"]:
                    checked["rejected"] += 1
                    continue
                text = render(json.loads(row["body"]))
                want = encode(text)
                checked["requests"] += 1
                if want != got["ids"]:
                    report["divergences"].append({"source": "request", "seq": got["seq"], **describe(text, got["ids"], want)})
    if a.replay:
        texts = list(random_texts(a.seed, a.texts))
        with tempfile.TemporaryDirectory(dir=Path(a.out).parent) as folder:
            src, dst = Path(folder) / "texts.jsonl", Path(folder) / "ids.jsonl"
            src.write_text("".join(json.dumps(t) + "\n" for t in texts))
            subprocess.run([a.replay, "--gguf", a.gguf, "--encode", src, "--out", dst] + ["--fast"] * a.fast, check=True)
            with open(dst) as f:
                for text, line in zip(texts, f, strict=True):
                    got, want = json.loads(line), encode(text)
                    checked["texts"] += 1
                    if got != want:
                        report["divergences"].append({"source": "text", **describe(text, got, want)})
    report["checked"] = checked
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({**{k: v for k, v in report.items() if k != "divergences"}, "divergences": len(report["divergences"])}))
    return bool(report["divergences"])


if __name__ == "__main__":
    sys.exit(main())
