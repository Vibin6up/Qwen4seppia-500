"""Do several agents with long private histories stay apart on one engine? Local servers only.

Every agent holds a synthetic dossier of its own. All dossiers have the same keys in the same places with
different random values, so a mix-up between sessions shows as another agent's value. Each turn asks one
agent for one of its own facts. A turn is `retained` when the exact own value is in the reply, and `foreign`
lists values of other agents, or of a dossier that was dropped. Foreign must stay zero.

  python3 isolate.py run --port P --agents N (--history H | --split TOTAL) --turns T --output FILE.jsonl
  python3 isolate.py summary FILE.jsonl [--json]

`run` exits with 1 after any foreign value, request error or fault of the harness. Wrong or missing answers
do not change the exit code: read the retained rate. Tool calls are only compared, never executed.
"""
import argparse
import collections
import http.client
import itertools
import json
import math
import random
import re
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

import bench
import bench2
from agentload import retry_after, wilson
from heldout import outside_git
from qualify import message_from, parse_call

SYSTEM = "You are a records clerk. You answer questions about the private dossier you were given, briefly and exactly."
ACK = "I have read my dossier and will answer from it."
INTERRUPTED = "tool interrupted, no result"
TOOL = dict(type="function", function=dict(
    name="lookup", description="Fetch the current value of one dossier entry.",
    parameters=dict(type="object", properties=dict(key=dict(type="string", description="Full name of the entry")),
                    required=["key"], additionalProperties=False)))
PATTERNS = ("roundrobin", "sync", "staggered", "burst")
PARTS = ("early", "middle", "late")
LONG_REPLY = 256        # Least max_tokens of tool calls and of the listings that get cancelled
STRIKES = 3             # Request errors in a row, for one agent, that end the run
COLD = 0.10             # A turn with history is cold when less than this share of its prompt was cached


# ---- Dossiers ----

WORDS = ("QUARTZ COBALT FALCON MARBLE TIMBER SAFFRON GRANITE WALNUT COPPER VELVET ORCHID TUNDRA BASALT CEDAR HERON INDIGO "
         "JASPER KESTREL LANTERN MAGNET NECTAR OBSIDIAN PEWTER RAVEN SIENNA THISTLE UMBER VIOLET WILLOW ZEPHYR").split()
# Loose on purpose: a leak that the model wrote in another style must not be missed.
CODE = re.compile(rf"(?<![a-z])({'|'.join(WORDS)})[\s*_‐-―-]{{0,3}}(\d{{4}})(?!\d)", re.I)
SITES = "depot harbor clinic archive foundry orchard station workshop terminal quarry".split()
KINDS = ["access code", "relay word", "seal mark", "gate phrase"]
FACTS = ("For the record, the {key} is {value}.", "Current entry: the {key} is {value}.", "Note that the {key} is {value}.")
FILLER = (
    "{Who} walked the {adj} {place} {when} and counted {n} {things} beside the {thing}.",
    "The {things} from the {place} arrived {when}, but {m} of them were {adj} and went back.",
    "{Who} asked {who} to move the {adj} {thing} before the {place} closes at {h}:{mm}.",
    "Nobody at the {place} remembers why {n} {things} were stored under a {adj} {thing}.",
    "A {adj} {thing} was repaired {when}; the invoice lists {n} hours and {m} spare {things}.",
    "Weather held up the delivery to the {place}, so {who} sorted {things} until {h}:{mm}.",
    "{Who} prefers the {adj} route past the {place}, although it takes {n} minutes longer.",
    "The meeting about {things} ended {when} without a decision on the {adj} {thing}.",
    "According to {who}, every {thing} in the {place} should be checked after {n} days.",
    "Since the {place} was painted, {who} keeps the {things} in row {m} next to a {adj} {thing}.",
    "{Who} wrote a short letter {when} to thank the {place} for its {adj} {things}.",
    "If the {thing} looks {adj}, {who} replaces it and notes the reading, last time {n} units.")
FILL = dict(
    who="Amara,Bertil,Chidi,Dolores,Emre,Farida,Goran,Hanneke,Ismael,Jolanta,Kenji,Lucinda,Mateus,Noor,Oskar,Priya".split(","),
    place="boathouse,greenhouse,loading bay,reading room,north stairwell,canteen,mill,tram shed,print shop,cold store,signal hut,dairy".split(","),
    thing="ladder,pump,cabinet,trolley,valve,ledger,workbench,awning,generator,scale,winch,kiln".split(","),
    things="crates,lamps,hinges,blankets,labels,barrels,brushes,cables,tiles,jars,gaskets,folders".split(","),
    adj="narrow,rusty,borrowed,heavy,spotless,crooked,temporary,noisy,faded,sturdy,damp,unmarked".split(","),
    when="on Monday,on Thursday,before noon,after the holiday,in early spring,late in the evening,during the inspection,last week".split(","))


def filler(rng, size):
    """About `size` characters of varied sentences without anything that looks like a value."""
    out, length = [], 0
    while length < size:
        words = {k: rng.choice(v) for k, v in FILL.items()}
        text = rng.choice(FILLER).format(**words, Who=rng.choice(FILL["who"]), n=rng.randint(2, 99), m=rng.randint(2, 40),
                                         h=rng.randint(6, 21), mm=f"{rng.randint(0, 59):02}")
        out.append(text)
        length += len(text) + 1
    return " ".join(out)


class Book:
    """Every dossier of a run, built before the first request. A pure function of its arguments."""

    def __init__(self, seed, agents, generations, facts, size, shared=0):
        # The shape is part of the key: two levels with one seed on one server share no values and no prefix.
        name = f"{seed}/{agents}/{size}/{shared}"
        rng = random.Random(name)
        names = [f"{site}-{n} {kind}" for site in SITES for n in range(10, 100) for kind in KINDS]
        self.keys = rng.sample(names, facts)
        thirds = [list(range(i * facts // 3, (i + 1) * facts // 3)) for i in range(3)]
        for third in thirds:
            rng.shuffle(third)
        self.order = [i for group in itertools.zip_longest(*thirds) for i in group if i is not None]
        codes = rng.sample(range(len(WORDS) * 9000), agents * generations * facts)
        self.owners, self.values, self.texts = {}, {}, {}
        common = "Handbook for all clerks.\n" + filler(random.Random(name + "/shared"), shared) + "\n\n" if shared else ""
        for k, (agent, generation) in enumerate(itertools.product(range(agents), range(generations))):
            own = [f"{WORDS[c // 9000]}-{1000 + c % 9000}" for c in codes[k * facts:(k + 1) * facts]]
            self.values[agent, generation] = own
            self.owners.update((value, (agent, generation)) for value in own)
            self.texts[agent, generation] = common + self.dossier(random.Random(f"{name}/{agent}/{generation}"), own, size - len(common))

    def dossier(self, rng, values, size):
        """Fact i of n sits at (i + 0.5) / n of the text."""
        step, out, length = size / len(values), [], 0
        for i, (key, value) in enumerate(zip(self.keys, values)):
            fact = rng.choice(FACTS).format(key=key, value=value)
            out += [filler(rng, (i + 0.5) * step - length), fact]
            length += len(out[-2]) + len(fact) + 2
        out.append(filler(rng, size - length))
        return "\n".join(filter(None, out))

    def part(self, fact):
        return PARTS[next(i for i in range(3) if fact < (i + 1) * len(self.keys) // 3)]

    def judge(self, text, agent, generation, value):
        """Verdict fields of one reply."""
        foreign, stray, others = [], 0, 0
        for hit in CODE.finditer(text):
            code = f"{hit[1].upper()}-{hit[2]}"
            owner = self.owners.get(code)
            if owner is None:
                stray += 1                      # In the style of a value but in no dossier of this run
            elif owner != (agent, generation):
                around = (max(0, hit.start() - 40), hit.end() + 40)
                foreign.append(dict(value=code, agent=owner[0], generation=owner[1], text=text[slice(*around)]))
            else:
                others += code != value
        exact = re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", text)
        return dict(retained=bool(exact), foreign=foreign, empty=not text.strip(), other_own=others, stray=stray)


def valid_call(message, key):
    """Exactly one call, of the right function, with exactly the right key."""
    calls = [c["function"] for c in message.get("tool_calls") or []]
    if len(calls) != 1:
        return False
    args, reasons = parse_call(calls[0], [TOOL])
    return not reasons and args["key"].strip("\n") == key      # The template wraps values in newlines.


def plan(seed, agents, turns, cancel, tools):
    """{(agent, turn): "cancel", "tool_ok" or "tool_interrupted"}. Exact shares of all turns, never both on one.

    The agents get equal numbers, give or take one, so that their service rates stay comparable. The last
    turn of an agent is never cancelled: every cancel has a turn of the same agent after it.
    """
    rng, total = random.Random(f"{seed}/plan"), agents * turns
    cancels, calls = (max(1, round(share * total)) if share else 0 for share in (cancel, tools))
    if cancels > total - agents or cancels + calls > total:
        raise ValueError("Too few turns for these --cancel and --tools shares")
    order, out, picked = rng.sample(range(agents), agents), {}, []
    for i in range(cancels + calls):
        agent = order[i % agents]
        slot = agent, rng.choice([t for t in range(turns - (i < cancels)) if (agent, t) not in out])
        out[slot] = "cancel"
        picked += [slot] if i >= cancels else []
    first = rng.randint(0, 1)
    rng.shuffle(picked)
    out.update((slot, ("tool_ok", "tool_interrupted")[(i + first) % 2]) for i, slot in enumerate(picked))
    return out


# ---- Run ----

class Agent:
    def __init__(self, number):
        self.number, self.generation, self.messages = number, -1, []
        self.history = False        # The server has already worked on this conversation
        self.tools = False          # The previous request declared tools
        self.seen = 0               # Cancels in the run when this agent's previous turn started
        self.errors, self.sock = 0, None


class Run:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.every = args.reset_every or args.turns
        size, shared = (round(x * args.chars_per_token) for x in (args.history, args.shared_prefix))
        self.book = Book(args.seed, args.agents, math.ceil(args.turns / self.every), args.facts, size, shared)
        self.plan = plan(args.seed, args.agents, args.turns, args.cancel, args.tools)
        self.agents = [Agent(n) for n in range(args.agents)]
        self.lock, self.halt, self.fault, self.cancels = threading.Lock(), threading.Event(), None, 0
        self.barrier = threading.Barrier(args.agents, action=self.next_burst if args.pattern == "burst" else None)
        self.zero, self.fire = time.monotonic(), None

    def now(self):
        return time.monotonic() - self.zero

    def write(self, row):
        with self.lock:
            print(json.dumps(row), file=self.out, flush=True)

    def fail(self, text):
        self.fault = self.fault or text
        self.halt.set()
        self.barrier.abort()
        for agent in self.agents:
            if sock := agent.sock:
                try:
                    sock.shutdown(socket.SHUT_RDWR)     # Wakes a thread that waits for data.
                except OSError:
                    pass

    # One request

    def post(self, agent, data, t0, cut):
        """Returns (first byte, events, was cut, None), or (None, None, False, seconds to wait) after HTTP 503.

        Times are seconds after t0. A deadline covers the whole request, because a server that sends
        keep-alive comments would never trip a plain socket timeout.
        """
        conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        response = None

        def limit():
            if self.halt.is_set():
                raise RuntimeError("the run was stopped")
            left = t0 + self.args.timeout - self.now()
            if left <= 0:
                raise TimeoutError(f"no complete reply in {self.args.timeout:g} s")
            agent.sock.settimeout(left)
        try:
            conn.connect()
            agent.sock = conn.sock
            limit()
            conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status == 503:
                response.read(200)
                return None, None, False, retry_after(response.getheader("Retry-After"))
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(200)!r}")
            first, events, pending = None, [], b""
            while not response.isclosed():
                limit()
                piece = response.read1(1 << 16)
                at = self.now() - t0
                if not piece:
                    break
                first = at if first is None else first
                *lines, pending = (pending + piece).split(b"\n")
                fresh = [(at, json.loads(line[5:])) for line in lines if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"]
                events += fresh
                if cut and message_from(fresh)["content"]:
                    return first, events, True, None
            return first, events, False, None
        finally:
            agent.sock = None
            if response:
                response.close()
            conn.close()

    def request(self, agent, kind, base, messages, value, tools=False, cut=False):
        """One request with its log line. Returns the assistant message, or None after an error or a cancel."""
        args = self.args
        reserve = args.max_tokens if kind == "ask" else max(LONG_REPLY, args.max_tokens)
        body = dict(model=args.model, messages=messages, temperature=0, max_tokens=reserve, reasoning_effort="none",
                    stream=True, stream_options=dict(include_usage=True))
        if tools:
            body["tools"] = [TOOL]
        data = json.dumps(body).encode()
        row = dict(type="request", kind=kind, **base, t0=self.now(), t1=None, ttfb_ms=None, first_ms=None, wait_ms=None,
                   prompt=None, cached=None, completion=None, reserve=reserve, finish=None, timings=None, retries=0,
                   backoff_ms=0.0, history=agent.history, cold=None, request_sha=bench.digest(data), error=None)
        labels = row["labels"] = list(base["labels"])
        if tools != agent.tools:
            labels.append("tools_switched")     # Changes the rendered system message, so the prefix is lost by design.
        agent.tools, message = tools, None
        try:
            while True:
                first, events, was_cut, wait = self.post(agent, data, row["t0"], cut)
                if events is not None:
                    break
                row["retries"] += 1
                began = self.now()
                self.halt.wait(min(wait, max(0.0, row["t0"] + args.timeout - began)))
                row["backoff_ms"] += 1000 * (self.now() - began)
                if self.halt.is_set() or self.now() >= row["t0"] + args.timeout:
                    raise RuntimeError("HTTP 503 until the deadline")
            message = message_from(events)
            row["ttfb_ms"] = None if first is None else 1000 * first
            if was_cut:
                row["first_ms"] = 1000 * events[-1][0]
            else:
                reply = bench2.digest_events({}, events)
                row.update(prompt=reply["prompt"], cached=reply["cached"], completion=reply["n"], finish=reply["finish"],
                           timings=reply.get("timings"), first_ms=1000 * reply["bursts"][0][0] if reply["bursts"] else None)
                prefill = (row["timings"] or {}).get("prompt_ms")
                if prefill is not None and row["first_ms"] is not None:
                    row["wait_ms"] = max(0.0, row["first_ms"] - prefill)
                if agent.history and row["cached"] is not None and row["prompt"]:
                    row["cold"] = row["cached"] - args.shared_prefix < COLD * (row["prompt"] - args.shared_prefix)
            text = " ".join([message["content"], *(c["function"]["arguments"] for c in message.get("tool_calls") or [])])
            row.update(self.book.judge(text, base["agent"], base["generation"], value))
            if kind != "ask":
                row["retained"] = None
            if kind == "tool":
                row["tool_call_valid"] = valid_call(message, self.book.keys[base["fact"]])
            if kind == "cancel":
                labels.append("cancelled" if was_cut else "cancel_missed")
            agent.history, agent.errors = True, 0
        except (RuntimeError, OSError, http.client.HTTPException, ValueError, LookupError, TypeError, AttributeError) as error:
            row["error"], message = f"{type(error).__name__}: {error}"[:300], None
            agent.errors += 1
        row["t1"] = self.now()
        # Also true for a turn that was waiting while another agent cancelled: it runs right after the cancel.
        with self.lock:
            if self.cancels > base["seen"]:
                labels.append("after_cancel")
            self.cancels += "cancelled" in labels
        labels += [name for name, on in (("cold", row["cold"]), ("retried", row["retries"])) if on]
        del row["seen"]
        self.write(row)
        if agent.errors >= STRIKES:
            self.fail(f"agent {agent.number}: {STRIKES} request errors in a row, last {row['error']}")
        return None if "cancelled" in labels else message

    # One turn

    def turn(self, agent, t):
        book, labels = self.book, []
        if t % self.every == 0:
            agent.generation, agent.history = agent.generation + 1, False
            text = book.texts[agent.number, agent.generation]
            agent.messages = [dict(role="system", content=SYSTEM), dict(role="user", content=text), dict(role="assistant", content=ACK)]
            labels += ["after_reset"] if t else []
        fact = book.order[t % len(book.order)]
        key, value = book.keys[fact], book.values[agent.number, agent.generation][fact]
        what = self.plan.get((agent.number, t), "ask")
        base = dict(agent=agent.number, turn=t, generation=agent.generation, fact=fact, part=book.part(fact), labels=labels, seen=agent.seen)
        agent.seen = self.cancels

        def user(text):
            return dict(role="user", content=text)
        if what == "cancel":
            # A long reply, so that the close meets a generation that is still running. The question leaves the history.
            ask = user("List every entry of your own dossier with its value, one per line, in order.")
            self.request(agent, "cancel", base, agent.messages + [ask], value, cut=True)
            return
        if what != "ask":
            ask = user(f'Call the lookup function now with the key "{key}". Do not answer in text.')
            message = self.request(agent, "tool", dict(base, labels=labels + ["tool"]), agent.messages + [ask], value, tools=True)
            valid = bool(message) and valid_call(message, key)
            if valid:       # A bad call is dropped from the history: a server may refuse to render it.
                calls = message["tool_calls"]
                calls[0]["id"] = calls[0]["id"] or f"call-{t}"
                result = value if what == "tool_ok" else INTERRUPTED
                agent.messages += [ask, dict(role="assistant", content=message["content"], tool_calls=calls),
                                   dict(role="tool", tool_call_id=calls[0]["id"], content=result)]
            labels.append(what if valid else "tool_invalid")
        if self.halt.is_set():
            return
        if any(value in m["content"] for m in agent.messages[2:]):
            labels.append("repeated")       # Also answerable from a later message, so no proof of the dossier.
        ask = user(f'What is the {key} in your own dossier? Reply with the value only.')
        message = self.request(agent, "ask", base, agent.messages + [ask], value)
        if message:
            agent.messages += [ask, dict(role="assistant", content=message["content"])]

    # Traffic

    def next_burst(self):
        """Runs once per wave, when all agents are idle: the next multiple of --burst-every."""
        every = self.args.burst_every
        self.fire = 0.0 if self.fire is None else max(self.fire + every, every * math.ceil(self.now() / every))

    def client(self, mine):
        """One thread. With roundrobin a single thread serves all agents, else each has its own."""
        args = self.args
        try:
            for t, agent in itertools.product(range(args.turns), mine):
                if args.pattern in ("sync", "burst"):
                    self.barrier.wait()
                if args.pattern == "burst":
                    self.halt.wait(max(0.0, self.fire - self.now()))
                if args.pattern == "staggered":
                    self.halt.wait(args.think if t else args.think * agent.number / args.agents)
                if self.halt.is_set():
                    return
                self.turn(agent, t)
        except threading.BrokenBarrierError:
            pass
        except Exception as error:      # A fault in the harness must end the run, not one quiet thread.
            self.fail(f"{type(error).__name__}: {error}")

    def go(self):
        groups = [self.agents] if self.args.pattern == "roundrobin" else [[a] for a in self.agents]
        threads = [threading.Thread(target=self.client, args=(g,)) for g in groups]
        self.zero = time.monotonic()
        for thread in threads:
            thread.start()
        try:
            for thread in threads:
                thread.join()
        except KeyboardInterrupt:
            self.fail("interrupted")
            for thread in threads:
                thread.join()
        self.write(dict(type="end", t=self.now(), fault=self.fault))


# ---- Summary ----

def outstanding(rows):
    """(time-weighted mean, maximum) of open requests between the first send and the last end."""
    marks = sorted([(r["t0"], 1) for r in rows] + [(r["t1"], -1) for r in rows])
    level = peak = area = 0
    for (at, step), (after, _) in zip(marks, marks[1:] + marks[-1:]):
        level += step
        peak = max(peak, level)
        area += level * (after - at)
    span = marks[-1][0] - marks[0][0] if marks else 0
    return (area / span if span else None), peak


def spread(values):
    return [min(values), statistics.median(values), max(values)] if values else None


def figures(rows):
    """Numbers for one agent or for all. Rates use the time from the first send to the last end of these rows."""
    asks = [r for r in rows if r["kind"] == "ask"]
    good = [r for r in asks if not r["error"]]
    kept = sum(r["retained"] for r in good)
    alone = [r for r in good if "repeated" not in r["labels"]]
    span = max(r["t1"] for r in rows) - min(r["t0"] for r in rows)
    measured = [r for r in rows if r["prompt"] is not None and r["cached"] is not None]
    prompt = sum(r["prompt"] for r in measured)
    out = dict(context=spread([r["prompt"] for r in good if r["prompt"]]), turns=len(good), retained=kept,
               retained_rate=kept / len(good) if good else None, retained_interval=wilson(kept, len(good)),
               dossier_only=[sum(r["retained"] for r in alone), len(alone)],
               foreign=sum(len(r.get("foreign") or []) for r in rows), empty=sum(bool(r.get("empty")) for r in rows),
               errors=sum(bool(r["error"]) for r in rows), cached_share=sum(r["cached"] for r in measured) / prompt if prompt else None,
               turns_per_min=60 * len(good) / span if span else None, retained_per_min=60 * kept / span if span else None,
               completion_per_s=sum(r["completion"] or 0 for r in rows) / span if span else None)
    for name in ("ttfb_ms", "wait_ms", "first_ms"):
        values = [r[name] for r in rows if r[name] is not None]
        out[name] = [bench2.percentile(values, 50), bench2.percentile(values, 95)]
    return out


def cold_cost(rows):
    """Cold requests with the prefill time they cost beyond the median warm request.

    Without server timings the time to first content stands in, which includes queueing.
    """
    done = [r for r in rows if r["cold"] is not None and r["first_ms"] is not None]
    timed = bool(done) and all((r["timings"] or {}).get("prompt_ms") is not None for r in done)

    def cost(r):
        return r["timings"]["prompt_ms"] if timed else r["first_ms"]
    cold, warm = [cost(r) for r in done if r["cold"]], [cost(r) for r in done if not r["cold"]]
    base = statistics.median(warm) if warm else None
    return dict(turns=sum(bool(r["cold"]) for r in rows), unforced=sum(bool(r["cold"]) and "tools_switched" not in r["labels"] for r in rows),
                with_history=sum(r["cold"] is not None for r in rows), basis="server prefill" if timed else "time to first content",
                total_ms=sum(cold), warm_median_ms=base, extra_ms=sum(max(0.0, c - base) for c in cold) if warm else None)


def summarize(rows):
    """Pure function of the rows of one file."""
    head, end = rows[0], next((r for r in rows if r["type"] == "end"), None)
    sent = [r for r in rows if r["type"] == "request"]
    out = dict(run=head, fault=end["fault"] if end else "the file has no end line", requests=len(sent), agents={})
    if not sent:
        return out
    for n in sorted({r["agent"] for r in sent}):
        out["agents"][n] = figures([r for r in sent if r["agent"] == n])
    asks = [r for r in sent if r["kind"] == "ask" and not r["error"]]
    labels = collections.Counter(x for r in sent for x in r["labels"])
    checked = collections.Counter(x for r in asks for x in r["labels"])
    kept = collections.Counter(x for r in asks if r["retained"] for x in r["labels"])
    calls = [r["tool_call_valid"] for r in sent if r.get("tool_call_valid") is not None]
    mean, peak = outstanding(sent)
    contexts = [a["context"][2] for a in out["agents"].values() if a["context"]]
    out.update(
        all=figures(sent), slowest=min(out["agents"], key=lambda n: out["agents"][n]["turns_per_min"] or 0),
        total_context=sum(contexts), reserve={k: max(r["reserve"] for r in sent if r["kind"] == k) for k in sorted({r["kind"] for r in sent})},
        longest_reply=max((r["completion"] or 0 for r in sent), default=0),
        cut_at_reserve=sum(r["finish"] == "length" for r in sent), cold=cold_cost(sent),
        prewarmed=sum(not r["history"] and (r["cached"] or 0) - head["shared_prefix"] > COLD * (r["prompt"] or 0) for r in sent),
        retries=sum(r["retries"] for r in sent), outstanding_mean=mean, outstanding_max=peak,
        parts={p: [sum(r["retained"] for r in asks if r["part"] == p), sum(r["part"] == p for r in asks)] for p in PARTS},
        labels={k: dict(requests=n, retained=kept[k], checked=checked[k]) for k, n in sorted(labels.items())},
        tool_calls=[sum(calls), len(calls)], other_own=sum(r.get("other_own") or 0 for r in sent), stray=sum(r.get("stray") or 0 for r in sent),
        foreign_lines=[dict(agent=r["agent"], turn=r["turn"], kind=r["kind"], labels=r["labels"], **{"from": [f["agent"], f["generation"]]},
                            value=f["value"], text=f["text"]) for r in sent for f in r.get("foreign") or []],
        error_lines=[f"agent {r['agent']} turn {r['turn']} {r['kind']}: {r['error']}" for r in sent if r["error"]])
    return out


def summary_text(s):
    def num(value, form="{:.1f}"):
        return "-" if value is None else form.format(value)

    def pair(values):
        return f"p50 {num(values[0])} ms, p95 {num(values[1])} ms"

    def row(n, a):
        low, mid, high = a["context"] or (None,) * 3
        mark = "  <- slowest" if n == s["slowest"] else ""
        return (f"  {n:>5}  {num(low, '{:.0f}')}/{num(mid, '{:.0f}')}/{num(high, '{:.0f}')}  {a['retained']}/{a['turns']}  {a['foreign']}  {a['errors']}  "
                f"{num(a['wait_ms'][1])}  {num(a['first_ms'][1])}  {num(a['turns_per_min'], '{:.2f}')}  {num(a['completion_per_s'], '{:.2f}')}{mark}")
    head, out = s["run"], []
    if s["fault"]:
        out.append(f"FAULT: {s['fault']}. Do not use this run.")
    if not s["agents"]:
        return "\n".join(out + ["No requests."])
    a, cold, slow = s["all"], s["cold"], s["agents"][s["slowest"]]
    low, high = a["retained_interval"] or (None, None)
    percent = "{:.1%}"
    out += [
        f"== {head['agents']} agents, target {head['history']} tokens each, {head['pattern']}, seed {head['seed']} ==",
        f"  measured context         per request {'/'.join(num(x, '{:.0f}') for x in a['context'] or [None])} (min/median/max), sum of the agents' maxima {s['total_context']}",
        f"  output reserve           {', '.join(f'{k} {n}' for k, n in s['reserve'].items())} tokens, longest reply {s['longest_reply']}, stopped by the limit {s['cut_at_reserve']}",
        f"  turns with a verdict     {a['turns']} of {head['planned']} planned",
        f"  retained                 {a['retained']}/{a['turns']} = {num(a['retained_rate'], percent)}, 95% interval {num(low, percent)} to {num(high, percent)}",
        "    from the dossier only  {}/{}; by place {}".format(*a["dossier_only"], ", ".join(f"{p} {x}/{n}" for p, (x, n) in s["parts"].items())),
        f"  foreign values           {a['foreign']}   (own value of another key {s['other_own']}, value of no dossier {s['stray']})",
        f"  empty / errors / 503     {a['empty']} / {a['errors']} / {s['retries']} retries",
        f"  cold requests            {cold['turns']} of {cold['with_history']} with history, {cold['unforced']} without a change of the tool list",
        f"    their {cold['basis']:<18} {num(cold['total_ms'])} ms in all, {num(cold['extra_ms'])} ms more than warm ones (median {num(cold['warm_median_ms'])} ms)",
        f"  prompt tokens cached     {num(a['cached_share'], percent)}",
        f"  time to first byte       {pair(a['ttfb_ms'])}",
        f"  queue wait               {pair(a['wait_ms'])}   (first content minus server prefill, retries included)",
        f"  time to first content    {pair(a['first_ms'])}",
        f"  outstanding requests     mean {num(s['outstanding_mean'], '{:.2f}')}, maximum {s['outstanding_max']}",
        f"  slowest agent            {s['slowest']}: {num(slow['turns_per_min'], '{:.2f}')} turns/min, {num(slow['retained_per_min'], '{:.2f}')} retained/min, "
        f"{num(slow['completion_per_s'], '{:.2f}')} tokens/s; queue wait {pair(slow['wait_ms'])}; first byte {pair(slow['ttfb_ms'])}",
        "  agent  context min/median/max  retained  foreign  errors  wait p95 ms  first content p95 ms  turns/min  tokens/s",
        *(row(n, x) for n, x in s["agents"].items())]
    if s["tool_calls"][1]:
        out.append("  valid tool calls         {}/{}".format(*s["tool_calls"]))
    out += [f"  label {k:<18} {x['requests']} requests, retained {x['retained']}/{x['checked']}" for k, x in s["labels"].items()]
    out += [f"  FOREIGN agent {f['agent']} turn {f['turn']} {f['kind']} {f['labels']}: {f['value']} belongs to agent {f['from'][0]}, "
            f"dossier {f['from'][1]}: {f['text']!r}" for f in s["foreign_lines"]]
    out += [f"  ERROR {text}" for text in s["error_lines"]]
    if s["prewarmed"]:
        out.append(f"  NOTE: {s['prewarmed']} requests of a new dossier met cached tokens. Was this seed used on this server before?")
    return "\n".join(out)


# ---- Commands ----

def run(args):
    head = dict(vars(args), type="run", output=args.output.name, planned=args.agents * args.turns)
    with args.output.open("x") as out:
        load = Run(args, out)
        head["planned"] -= sum(kind == "cancel" for kind in load.plan.values())
        load.write(head)
        load.go()
    result = summarize(read(args.output))
    print(summary_text(result), flush=True)
    return 1 if result["fault"] or not result["agents"] or result["all"]["foreign"] or result["all"]["errors"] else 0


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="action", required=True)
    s = sub.add_parser("summary")
    s.add_argument("file", type=Path)
    s.add_argument("--json", action="store_true")
    r = sub.add_parser("run", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--output", type=Path, required=True, help="new JSON lines file outside any Git tree")
    r.add_argument("--agents", type=int, required=True)
    r.add_argument("--turns", type=int, required=True, help="turns per agent")
    size = r.add_mutually_exclusive_group(required=True)
    size.add_argument("--history", type=int, help="target prompt tokens per agent")
    size.add_argument("--split", type=int, help="target prompt tokens of all agents together")
    r.add_argument("--shared-prefix", type=int, default=0, help="tokens of the history that all agents have in common, at its start")
    r.add_argument("--facts", type=int, default=24)
    r.add_argument("--max-tokens", type=int, default=48, help=f"output reserve of a question (tool calls and cancelled listings: at least {LONG_REPLY})")
    r.add_argument("--pattern", choices=PATTERNS, default="roundrobin")
    r.add_argument("--think", type=float, help="staggered: seconds between the turns of one agent")
    r.add_argument("--burst-every", type=float, help="burst: seconds between two waves")
    r.add_argument("--cancel", type=float, default=0.0, help="share of turns closed after the first content")
    r.add_argument("--tools", type=float, default=0.0, help="share of turns with a tool call, half of them interrupted")
    r.add_argument("--reset-every", type=int, help="turns after which an agent starts a new dossier")
    r.add_argument("--seed", type=int, default=20261221)
    r.add_argument("--model", default="qwen4-35b-a3b")
    r.add_argument("--timeout", type=float, default=600.0, help="seconds for one request, waits after HTTP 503 included")
    r.add_argument("--chars-per-token", type=float, default=4.15, help="estimate used to size the dossiers")
    args = cli.parse_args(argv)
    if args.action == "summary":
        result = summarize(read(args.file))
        print(json.dumps(result, indent=1) if args.json else summary_text(result))
        return 0
    if args.split:
        args.history = args.split // max(1, args.agents)
    if not 1 <= args.agents <= 64 or args.turns < 1 or not 3 <= args.facts <= 200 or args.max_tokens < 1 or args.timeout <= 0:
        r.error("Use 1 to 64 agents, at least one turn, 3 to 200 facts, and a positive --max-tokens and --timeout")
    if not 0 <= args.shared_prefix < args.history or (args.history - args.shared_prefix) * args.chars_per_token < 80 * args.facts:
        r.error("The private part of the history is too short for its facts")
    if not (0 <= args.cancel < 1 and 0 <= args.tools <= 1):
        r.error("--cancel and --tools are shares from 0 to 1")
    if args.reset_every is not None and not 1 <= args.reset_every < args.turns:
        r.error("--reset-every must be at least 1 and below --turns, or nothing is reset")
    for name, pattern in (("think", "staggered"), ("burst_every", "burst")):
        value = getattr(args, name)
        if (value is not None) != (args.pattern == pattern) or value is not None and value <= 0:
            r.error(f"--{name.replace('_', '-')} takes a positive number and goes with --pattern {pattern}, and only with it")
    try:
        args.output = outside_git(args.output)
        plan(args.seed, args.agents, args.turns, args.cancel, args.tools)
    except ValueError as error:
        r.error(str(error))
    if args.output.exists():
        r.error(f"{args.output} exists. Choose a new file")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
