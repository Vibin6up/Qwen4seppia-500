"""Deterministic synthetic chat requests for the CPU prompt replay. No private or downloaded text."""
import argparse
import copy
import json
import random

# Literal strings the Qwen4 template or vocabulary treats as control tokens.
CONTROL = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>",
           "</tool_call>", "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>",
           "<|vision_end|>", "<|fim_prefix|>", "<|file_sep|>"]
# Pieces of control tokens, whole tokens split by a character and plain look-alikes.
NEAR = ["<|im_", "start|>", "<|im_start", "|>", "<", "<|", "<|im_end|", "< |im_end|>", "<think", "think>",
        "<tool_call", "<|im_start|><|im_end|>", "<<|im_end|>>", "<function=read_file>", "</parameter>", "<tools>"]
UNICODE = ["café", "cafe\u0301", "A\u030a\u0323ngstro\u0308m", "👩‍👩‍👧‍👦", "🏳️‍🌈", "👍🏽", "🇨🇦🇯🇵", "漢字かな交じり文",
           "模型推理速度测试", "한국어 문장", "שלום עולם", "مرحبا بالعالم", "हिन्दी में पाठ", "ภาษาไทย", "Ωμέγα", "Ünïcödé",
           "\u200b", "\u200d", "\ufeff", "\u00a0", "\u2028", "\u3000", "\u0085", "ſ's", "'ſ", "½", "Ⅷ", "٣٤٥", "𝒳𝔘",
           "\u0301", "\U0010ffff", "\ue000", "\t", "\r\n", "\x0b", "\x00", "İi", "ǅ"]
WORDS = """the a of to in and is that for with on as we it be this from by are not have an at when each file test
model value state result time request server error build change path cache token order small large first next last
before after between because should would could might return check write read update remove create verify measure
compare explain describe function class method queue thread buffer index window prompt context history session agent
planner worker report number string object array list table record field schema version branch commit patch review
weather river mountain library garden kitchen travel music language letter paper evening morning winter summer
reasonable approach however therefore although sometimes usually probably carefully directly eventually""".split()


def prose(rng, size):
    out, n = [], 0
    while n < size:
        words = [rng.choice(WORDS) for _ in range(rng.randint(5, 18))]
        if rng.random() < .15:
            words.insert(rng.randrange(len(words)), rng.choice(["doesn't", "we'll", "I'm", "3.14", "2026", "O(n²)", "e.g."]))
        s = " ".join(words).capitalize() + rng.choice([". ", ". ", "? ", ".\n\n", ":\n- "])
        out.append(s)
        n += len(s)
    return "".join(out)


def code(rng, size):
    out, n = [], 0
    while n < size:
        name = "_".join(rng.sample(WORDS, 2))
        s = (f"def {name}({rng.choice(WORDS)}, limit={rng.randrange(4096)}):\n"
             f"    \"\"\"{prose(rng, 40).strip()}\"\"\"\n"
             f"    for i in range(limit):\n        if {rng.choice(WORDS)}[i] != 0x{rng.getrandbits(32):08x}:\n"
             f"            return {{\"{rng.choice(WORDS)}\": i, 'ok': False}}\n    return None\n\n")
        out.append(s)
        n += len(s)
    return "".join(out)


def tool_text(rng, size):
    """Mixed build log, JSON, listing and source, cut to exactly size bytes of ASCII."""
    out, n = [], 0
    while n < size:
        kind = rng.randrange(4)
        if kind == 0:
            s = "".join(f"[{i:4d}/{rng.randrange(1000, 9999)}] Building CXX object src/{rng.choice(WORDS)}/"
                        f"{rng.choice(WORDS)}_{rng.getrandbits(24):06x}.cpp.o\n" for i in range(12))
        elif kind == 1:
            s = json.dumps([{"id": rng.getrandbits(48), "name": rng.choice(WORDS), "score": rng.random(),
                             "tags": rng.sample(WORDS, 3)} for _ in range(6)], indent=2) + "\n"
        elif kind == 2:
            s = "".join(f"-rw-r--r-- 1 user user {rng.randrange(10**7):>9} Dec {rng.randrange(1, 29):2d} 12:"
                        f"{rng.randrange(60):02d} {rng.choice(WORDS)}-{rng.getrandbits(64):016x}.log\n" for _ in range(10))
        else:
            s = code(rng, 600)
        out.append(s)
        n += len(s)
    return "".join(out).encode("ascii", "replace")[:size].decode()


def unicode_text(rng, size):
    out, n = [], 0
    while n < size:
        s = rng.choice(UNICODE) + rng.choice(["", " ", "  ", "\n", ", ", "—"])
        if rng.random() < .3:
            s += rng.choice(WORDS) + " "
        out.append(s)
        n += len(s.encode())
    return "".join(out)


def special_text(rng, size):
    out, n = [], 0
    while n < size:
        s = rng.choice(CONTROL if rng.random() < .5 else NEAR) + rng.choice(["", " ", "\n", rng.choice(WORDS)])
        out.append(s)
        n += len(s)
    return "".join(out)


def tool_schemas():
    def fn(name, text, props, required):
        return {"type": "function", "function": {"name": name, "description": text, "parameters": {
            "type": "object", "properties": props, "required": required, "additionalProperties": False}}}
    text = {"type": "string"}
    return [
        fn("read_file", "Read a UTF-8 file. Returns at most `limit` lines.",
           {"path": {**text, "description": "Path relative to the workspace"},
            "range": {"type": "object", "properties": {"start": {"type": "integer", "minimum": 1},
                                                       "limit": {"type": "integer", "default": 2000}}}}, ["path"]),
        fn("edit_file", "Replace exact text in a file.",
           {"path": text, "edits": {"type": "array", "items": {"type": "object", "properties": {
               "old": text, "new": text, "mode": {"type": "string", "enum": ["once", "all"]}},
               "required": ["old", "new"]}}}, ["path", "edits"]),
        fn("run_command", "Run a command in the sandbox. <not a tag> & \"quotes\" — naïve ünicode.",
           {"command": text, "timeout_s": {"type": ["number", "null"]},
            "env": {"type": "object", "additionalProperties": {"anyOf": [text, {"type": "null"}]}}}, ["command"]),
    ]


class History:
    """One conversation. Every method returns the next request and leaves the history ready to continue."""

    def __init__(self, seed, target_bytes, shared_system=False):
        self.rng = random.Random(seed)
        self.calls = 0
        self.effort = "none"
        self.tools = tool_schemas()
        system = "You are a careful assistant. " + prose(random.Random(0) if shared_system else self.rng, 600)
        self.messages = [{"role": "system", "content": system}]
        while self.size() < target_bytes:
            r = self.rng.random()
            left = max(200, target_bytes - self.size())
            if r < .5:
                self.turn(prose(self.rng, min(left, self.rng.randint(100, 900))))
            elif r < .7:
                self.turn(code(self.rng, min(left, 900)))
            else:
                self.user(prose(self.rng, 120))
                self.call(tool_text(self.rng, min(left, self.rng.choice([500, 2000, 6000]))))
                self.assistant(prose(self.rng, 200))
        self.user(prose(self.rng, 150))

    def size(self):
        return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", ""))) for m in self.messages)

    def user(self, text):
        self.messages.append({"role": "user", "content": text})

    def assistant(self, text):
        self.messages.append({"role": "assistant", "content": text})

    def turn(self, text):
        self.user(text)
        self.assistant(prose(self.rng, self.rng.randint(80, 700)))

    def call(self, reply):
        self.calls += 1
        cid = f"call_{self.calls:024x}"
        args = {"path": "src/" + self.rng.choice(WORDS) + ".py",
                "edits": [{"old": code(self.rng, 150), "new": code(self.rng, 200) + "\t\"é\\n\"", "mode": "once"}]}
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": "edit_file", "arguments": json.dumps(args, ensure_ascii=False)}}]})
        self.messages.append({"role": "tool", "tool_call_id": cid, "content": reply})

    def request(self, cls, messages=None, **extra):
        body = {"model": "local", "messages": self.messages if messages is None else messages, "tools": self.tools,
                "reasoning_effort": self.effort, "temperature": 0.6, "max_tokens": 512, "stream": True, **extra}
        return {"class": cls, "body": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}

    def append(self, cls, text):
        self.assistant(prose(self.rng, self.rng.randint(80, 700)))
        self.user(text)
        return self.request(cls)

    def sequence(self, appends, big_reply):
        rng = self.rng
        yield self.request("cold")
        for _ in range(appends):
            yield self.append("append", prose(rng, rng.randint(60, 600)))
        for _ in range(max(2, appends // 2)):
            yield self.append("append_unicode", unicode_text(rng, 600))
        for _ in range(max(2, appends // 2)):
            yield self.append("append_special", special_text(rng, 400))
        for size, cls in ((4096, "tool_4k"), (32768, "tool_32k"), (200000, "tool_200k")):
            if size > 32768 and not big_reply:
                continue
            for _ in range(2):
                self.call(tool_text(rng, size))
                yield self.request(cls)
                # The client compacts the reply before the next turn, a late edit.
                self.messages[-1]["content"] = "[compacted] " + prose(rng, 200)
                yield self.append("after_compaction", prose(rng, 200))
        for _ in range(4):
            self.messages[-1]["content"] = prose(rng, rng.randint(60, 600))
            yield self.request("late_edit")
        for _ in range(3):
            draft = copy.deepcopy(self.messages)
            draft[-1]["content"] += " " + prose(rng, 300)
            yield self.request("cancelled", draft)  # never committed to the history
            yield self.append("after_cancel", prose(rng, 200))
        yield self.request("rejected", max_tokens=0)  # fails after rendering
        yield self.append("after_rejected", prose(rng, 200))
        yield self.request("retry")
        yield self.request("retry")
        for effort in ("high", "none", "high", "none"):
            self.effort = effort
            yield self.request("effort_toggle")
        full = self.tools
        for tools in (full[:2], full):
            self.tools = tools
            yield self.request("tools_change")
        for index in (0, 1):
            self.messages[index]["content"] = "Revised. " + self.messages[index]["content"]
            yield self.request("early_edit")
            yield self.append("append", prose(rng, 200))
        yield {"class": "bad_unicode", "body": '{"messages":[{"role":"user","content":"lone \\ud800 surrogate"}]}'}
        yield {"class": "bad_unicode",
               "body_hex": b'{"messages":[{"role":"user","content":"\xff\xfe raw"}]}'.hex()}
        yield self.append("append", prose(rng, 200))


def fuzz(seed, count):
    """Short prompts with random edits near control tokens, whitespace runs and combining marks."""
    rng = random.Random(seed)
    pool = CONTROL + NEAR + UNICODE + WORDS[:20] + [" ", "  ", "\n", "\n\n", " \n ", "'s", "'LL", "123", "/", "!!!", "\n<"]
    messages = [{"role": "user", "content": "hi"}]
    for _ in range(count):
        op = rng.random()
        if op < .35 or len(messages) < 2:
            messages.append({"role": rng.choice(["user", "assistant", "system", "tool"]), "content": ""})
        elif op < .45:
            messages = messages[:rng.randint(1, len(messages))]
        elif op < .5:
            messages = [{"role": "user", "content": rng.choice(pool)}]
        target = messages[-1 if rng.random() < .7 else rng.randrange(len(messages))]
        text = target["content"]
        for _ in range(rng.randint(1, 5)):
            at = rng.randint(max(0, len(text) - 12), len(text))
            cut = rng.randint(0, 3)
            text = text[:at] + rng.choice(pool) + text[at + cut:]
        target["content"] = text
        yield {"class": "fuzz", "history": 0, "body": json.dumps(
            {"messages": messages, "reasoning_effort": "none"}, ensure_ascii=rng.random() < .3)}


def label(rows, history):
    for row in rows:
        yield {**row, "history": history}


def workload(tokens, seed=57, histories=1, order="round-robin", shared_system=False, appends=8, bytes_per_token=3.4):
    target = int(tokens * bytes_per_token)
    runs = []
    for h in range(histories):
        history = History(seed * 1000 + h, target, shared_system)
        runs.append(label(history.sequence(appends, tokens >= 32000), h))
    width = 5 if order == "burst" else 1  # consecutive requests per history
    while runs:
        alive = []
        for run in runs:
            for _ in range(width):
                item = next(run, None)
                if item is None:
                    break
                yield item
            else:
                alive.append(run)
        runs = alive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="JSON lines path, keep it outside Git")
    p.add_argument("--tokens", type=int, default=8000, help="approximate history size")
    p.add_argument("--seed", type=int, default=57)
    p.add_argument("--histories", type=int, default=1)
    p.add_argument("--order", choices=["round-robin", "burst"], default="round-robin")
    p.add_argument("--shared-system", action="store_true")
    p.add_argument("--appends", type=int, default=8)
    p.add_argument("--fuzz", type=int, default=0, help="write this many fuzz requests instead")
    a = p.parse_args()
    rows = fuzz(a.seed, a.fuzz) if a.fuzz else workload(a.tokens, a.seed, a.histories, a.order, a.shared_system, a.appends)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} requests")


if __name__ == "__main__":
    main()
