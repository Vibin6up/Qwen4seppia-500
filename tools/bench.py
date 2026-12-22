"""Serial synthetic client for local Seppia. Never execute returned code or tools."""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path

import prompts as p


def schedule(suite):
    requests = []

    def ask(stage, key, prompt, temp, seed, cap, expected=None):
        messages = prompt if isinstance(prompt, list) else [dict(role="user", content=prompt)]
        body = dict(model="qwen4-35b-a3b", messages=messages, temperature=temp,
                    max_tokens=cap, reasoning_effort="none", stream=True,
                    stream_options={"include_usage": True})
        if temp:
            body.update(seed=seed, top_k=20, top_p=0.95)
        requests.append((stage, str(key), body, expected))

    if suite == "prefix":
        p.prefix(lambda key, q, expected=None, limit=32, temp=0:
                 ask("prefix", key, q, temp, 43017, limit, expected))
        return requests
    warm = "How does steam power a train?"
    for _ in range(2):
        ask("warm", -1, warm, .7, 12, 64)

    def conversations(triples, direction, seed, temps=(.6, .8, 1.), fresh=False):
        for i, (a, b, c) in enumerate(triples):
            msgs = [dict(role=r, content=z) for r, z in
                    zip(["user", "assistant", "user"], [a, b, c + direction])]
            if fresh:
                ask("reset", -1, "Explain how trains turn corners.", .6, 91, 36)
            else:
                ask("reset", -1, warm, .6, 12, 36)
            ask("fresh" if fresh else "timed", i, msgs, temps[i % 3], seed+i, 512)

    conversations(p.FIRST, " Keep it conversational, about 140 words.", 90214)
    conversations([(a, "Tell me more. What's on your mind?", b) for a, b in p.SECOND],
                  " Aim for around 130 words, in a conversational style.", 98749)
    conversations(p.THIRD, " Keep this conversational, around 125 words.", 231217, (1., .6, .8))
    for key, prompt, _ in p.CODE:
        ask("code", key, prompt + " Write Python 3. Return one complete code block only, with no examples. Use only the standard library.", 0, 0, 512)
    for i, (q, fmt, answers) in enumerate(p.FORMAT):
        msg = q + " Give exactly one line per answer, no heading, bullets or numbering. Each line must follow this template, replacing [answer] with the answer: " + fmt.format(x="[answer]")
        ask("reset", -1, "What is a hummingbird?", .6, 12, 32)
        ask("quality", i, msg, (.6, .8, 1.)[i % 3], 901+i, 192,
            "\n".join(fmt.format(x=x) for x in answers))
    for i, (q, answer) in enumerate(p.CHECKS):
        ask("reset", -1, "What is a hummingbird?", .6, 12, 32)
        ask("check", i, q, 0, 1, 80, answer)
    for i, (path, a, b) in enumerate([("src/ledger.rs", 10, 45), ("tests/calc.py", 3, 25), ("lib/data.ts", 70, 90)]):
        props = {k: dict(type=t) for k, t in [("path", "string"), ("start_line", "integer"), ("end_line", "integer")]}
        tool = dict(type="function", function=dict(name="read_file", description="Read a line range",
                    parameters=dict(type="object", properties=props, required=list(props))))
        msg = f"Call read_file exactly once for {path} lines {a} to {b} inclusive."
        body = dict(model="qwen4-35b-a3b", temperature=0, max_tokens=512, reasoning_effort="none",
                    tools=[tool], messages=[dict(role="user", content=msg)])
        requests.append(("tool", str(i), body, dict(path=path, start_line=a, end_line=b)))
    for j, prompt in enumerate(["Describe five ways to use gears in a classroom.",
                                "Write a short story about a boat on a frozen lake."]):
        for n in (96, 7, 15, 31, 96):
            ask("rollback", j, prompt, 0, 0, n)
            ask("interleave", 0, "What is a hat?", 0, 0, 10)
    conversations(p.FRESH, " Keep this conversational, about 130 words.", 446701, fresh=True)
    if suite == "full":
        p.extras(lambda key, q, limit=32, answer=None, temperature=0:
                 ask("extra", key, q, temperature, 54202, limit, answer))
    return requests


def digest(b):
    return hashlib.sha256(b).hexdigest()


def run(port, stage, name, body, expected):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data, {"Content-Type": "application/json"})
    rec = dict(stage=stage, name=name, request_sha=digest(data))
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as response:
        if stage == "tool":
            choice = json.load(response)["choices"][0]
            try:
                call, = choice["message"]["tool_calls"]
                func = call["function"]
                ok = func["name"] == "read_file" and json.loads(func["arguments"]) == expected
            except (KeyError, ValueError, TypeError):
                ok = False
            return dict(rec, check=ok, finish=choice["finish_reason"], elapsed=time.monotonic()-start)
        first = last = finish = None
        usage, answer, reasoning = {}, "", ""
        for line in response:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                if delta.get("content") or delta.get("reasoning_content"):
                    last = time.monotonic()
                    first = first or last
                    answer += delta.get("content") or ""
                    reasoning += delta.get("reasoning_content") or ""
    end = time.monotonic()
    n = usage["completion_tokens"]
    if not n or not first or not finish:
        raise RuntimeError(f"Incomplete response for {stage} {name}")
    return dict(rec, prompt=usage["prompt_tokens"], n=n, first_ms=1000*(first-start),
                cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                elapsed=end-start, decode=(n-1)/(last-first) if last > first else None,
                reasoning=len(reasoning), finish=finish, sha=digest(answer.encode()), answer=answer,
                check=answer.strip() == expected if expected is not None else None)


def report(rows):
    for label, stages in [("chat", ("timed", "fresh")), ("Python", ("code",))]:
        part = [r for r in rows if r["stage"] in stages]
        if not part:
            continue
        if any(not r["decode"] or r["reasoning"] for r in part):
            raise ValueError("Unmeasurable stream or unexpected reasoning")
        n = sum(r["n"]-1 for r in part)
        rate = n/sum((r["n"]-1)/r["decode"] for r in part)
        wall = sum(r["n"] for r in part)/sum(r["elapsed"] for r in part)
        ttft = statistics.median(r["first_ms"] for r in part)
        print(f"{label}: {len(part)} replies, {rate:.2f} decode tok/s, {wall:.2f} overall, {ttft:.2f} ms median first content")
    for stage in ("quality", "tool", "check", "extra", "prefix"):
        checks = [r["check"] for r in rows if r["stage"] == stage and r["check"] is not None]
        if checks:
            print(stage, sum(checks), "/", len(checks))
    for key in ("0", "1"):
        r = [x["answer"] for x in rows if x["stage"] == "rollback" and x["name"] == key]
        if r:
            print("prefix stability", key, len(r) == 5 and r[0] == r[-1] and all(r[0].startswith(s) for s in r))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=["core", "full", "prefix"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--port", type=int, default=18500)
    args = cli.parse_args()
    rows = []
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out:
        for task in schedule(args.suite):
            row = run(args.port, *task)
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            print(len(rows), *task[:2], row.get("first_ms"), row.get("decode"), flush=True)
    report(rows)
