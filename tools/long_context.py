"""Rebuild the concurrent history benchmark inputs and its scoring rules offline."""
import argparse
import hashlib
import json
import re
from functools import lru_cache

from four_clients import example
from swarm_bench import judge, task

SHORT = {"tool": ("tool", 208), "shortedit": ("edit", 0), "code": ("code", 400)}
LONG = {"cold": "read", "cached": "read", "correct": "correct", "edit": "edit", "repeat": "edit"}
PHASES = (*SHORT, *LONG)
WARM = ("cached", "correct", "edit", "repeat")
DIGEST = {
    4: "8937a2b094755d2a556946a1b4025e8ac25f0446e33596d2129a6e8692d31d09",
    8: "96d5da4b4df905096637e28f59e126bd8df46c71550664cd7bb9ee55295eb5cf",
}


@lru_cache(maxsize=96)
def fixture(n, phase, worker):
    if n not in DIGEST or worker not in range(n) or phase not in PHASES:
        raise ValueError("Invalid layout, phase or worker")
    if phase in SHORT:
        kind, offset = SHORT[phase]
        index = worker + offset
        question, _, key = task(kind, index)
        return [{"role": "user", "content": question}], key, 512 if kind == "edit" else 256, index
    messages, expected = example(worker, LONG[phase], "four" if n == 4 else "eight")
    return messages, expected, 192, None


def body(n, phase, worker):
    messages, _, limit, index = fixture(n, phase, worker)
    request = dict(messages=messages, model="qwen4-35b-a3b", max_tokens=limit, temperature=0,
                   stream=True, stream_options={"include_usage": True}, reasoning_effort="off")
    if index is None:
        request["seed"] = 8110 + worker
    return request


def grade(n, phase, worker, answer, finish):
    """Return (passes, foreign marker detected). Never run an answer."""
    _, expected, _, index = fixture(n, phase, worker)
    if index is None:
        foreign = set()
        for other in range(n):
            if other != worker:
                for tag in ("cold", "correct"):
                    foreign.update(re.findall(r"\b\d{7}\b", fixture(n, tag, other)[1]))
        leaked = bool(foreign.intersection(re.findall(r"\b\d{7}\b", answer)))
        passed = answer == expected
    else:
        leaked = any(key != expected for key in re.findall(r"run_[0-9a-f]{9}", answer))
        passed = judge(SHORT[phase][0], index, answer)
    return passed and finish == "stop", leaked


def verify(n):
    rows = [fixture(n, phase, i) for phase in PHASES for i in range(n)]
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    if digest != DIGEST[n]:
        raise ValueError(f"{n}-client fixture mismatch {digest}")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clients", type=int, choices=DIGEST)
    parser.add_argument("--request", nargs=2, metavar=("PHASE", "WORKER"))
    args = parser.parse_args()
    digest = verify(args.clients)
    if args.request:
        print(json.dumps(body(args.clients, args.request[0], int(args.request[1]))))
    else:
        print(args.clients, digest)
