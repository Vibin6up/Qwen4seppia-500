"""Seeded held-out sampled chat. Synthetic text only. Never execute returned code or tools.

`manifest` prints a hash over every request body, so two machines can prove that
they used the same set. `run` sends the set with bench2 and prints its summary.
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

import bench
import bench2
import prompts

MASTER = 20261221
COUNT = 180
SUSTAINED = 24
TEMPERATURES = (.6, .8, 1.)
STAGES = ("short", "medium", "sustained")

SLOTS = dict(
    place=["Harrowmere", "Tindle Quay", "Oskel Bridge", "Farrowdale", "Little Venning", "Cobbler's Reach",
           "Marlow Fen", "Pellgate", "Saint Orrin", "Upper Dask", "Wrenhollow", "Kettle Sound"],
    person=["Imke", "Tobiah", "Rosalind", "Anselm", "Priya", "Dovid", "Maren", "Oluwaseun", "Hestia", "Joaquim",
            "Nerys", "Casimir"],
    group=["the evening volunteers", "a crew of retired millwrights", "six apprentices", "the seed swap committee",
           "a school robotics club", "the harbour rowing team", "two part-time archivists", "the allotment society"],
    tool=["a hand plane", "a treadle lathe", "a flatbed scanner", "a bench grinder", "a label printer",
          "a soil auger", "a bookbinder's press", "a kiln controller", "a dehumidifier", "a bandsaw"],
    thing=["seed envelopes", "tide logbooks", "wooden clock cases", "beehive frames", "map drawers",
           "bicycle wheels", "canvas tents", "glass negatives", "weather vanes", "rope splices",
           "garden sieves", "music stands"],
    season=["early spring", "a wet October", "the week after midsummer", "a dry January", "the first hard frost"],
    n=[str(n) for n in range(3, 48)],
)

SETTINGS = [
    "I look after {thing} for {group} in {place}, and we have {n} of them waiting.",
    "{person} left me in charge of {tool} at the {place} workshop, along with {n} {thing}.",
    "In {place} we are planning an open day during {season}, mostly to show off {thing}.",
    "Our logbook at {place} says {n} {thing} were moved in {season}, but nobody signed the entry.",
    "{person} and I share a shed in {place} with {tool} and far too many {thing}.",
    "The library in {place} lends out {thing} as well as books, and {person} wants to double the stock.",
    "I am writing a field guide to {thing} for {group}, set around {place}.",
    "We budget for {n} {thing} a year at {place}, and {season} is when most of them wear out.",
]

QUESTIONS = [
    "Which three things would you check before spending any money, and why in that order?",
    "What is the strongest argument against carrying on the way we do now?",
    "Compare storing {thing} upright with storing them flat, and pick one.",
    "How would you teach a newcomer to use {tool} without overwhelming them?",
    "Describe what a good first hour looks like when {group} turn up.",
    "What tends to go wrong with {thing} in {season}, and what are the early signs?",
    "Set out a rota that is fair to {person}, who can only come every other week.",
    "Explain to {group} why humidity matters here, using something they already know.",
    "Suggest a labelling scheme for {thing} that still makes sense in ten years.",
    "Write the opening of a short story in which {person} finds something odd among the {thing}.",
    "What would you measure for a month before deciding whether {tool} is worth repairing?",
    "Turn this into a notice for the door that sounds welcoming and still sets limits.",
    "If only {n} minutes were free each day, what routine would keep everything in order?",
    "What questions should I put to {person} before we change anything?",
]

REPLIES = [
    "That sounds manageable. The {thing} are usually the slow part, so I would start by counting them.",
    "I would separate the urgent work from the merely untidy. {person} may already know which is which.",
    "Good to know. With {group} involved, a written plan on one page will help more than a long meeting.",
    "Then {season} sets the deadline. Let us keep {tool} out of it until the basics are settled.",
    "Two options stand out: do less but finish it, or split the work across {place} in small batches.",
]

FOLLOWUPS = [
    "{person} disagrees with part of that. Which part is easiest to defend?",
    "We tried something like it with {n} {thing} and it stalled halfway. What would you change?",
    "Suppose {tool} is out of action for a fortnight. Does your advice still hold?",
    "Now assume {group} can only meet after dark. Rework the idea around that.",
    "Go back to what I first told you about and connect it to {season}.",
    "What is the cheapest version of this that would still be worth doing in {place}?",
]

LENGTHS = dict(
    short=("Keep it to roughly 60 words.", "About 60 words is plenty.", "Four sentences at most, please."),
    medium=("Around 150 words would suit me.", "Two paragraphs, near 150 words in total.",
            "Take about 150 words and stay concrete."),
    sustained=("Write a thorough guide of at least 1,100 words in eight titled sections, each with full paragraphs.",
               "I want a long, detailed answer: ten sections of about 120 words each, written as prose."),
)
CAPS = dict(short=384, medium=768, sustained=3072)

DUTIES = ["open the shutters", "check the damp meter", "sweep under the benches", "sign the logbook",
          "count the loan slips", "empty the drip trays", "wind the wall clock", "test the alarm lamp",
          "sort the returns shelf", "oil the hinges", "air the store room", "update the wall chart"]
REASONS = ["because the previous shift often forgets", "since repairs cost more than prevention",
           "so that the next person can trust the record", "because visitors notice it first",
           "as the insurer asks for evidence each quarter", "since the building shifts with the weather"]


def system_prompt(variant, seed=MASTER):
    """A synthetic handbook of about 8,500 characters. Token count depends on the tokenizer."""
    rng = random.Random(f"system:{seed}:{variant}")
    place, lead = rng.choice(SLOTS["place"]), rng.choice(SLOTS["person"])
    out = [f"You are the assistant for the {place} community workshop and lending library. {lead} coordinates it. "
           "Answer members in plain language, say when you are unsure, and never invent a booking or a price. "
           "Use the handbook below as background. Do not quote it unless a member asks."]
    for number in range(1, 15):
        thing, tool, group, person = (rng.choice(SLOTS[k]) for k in ("thing", "tool", "group", "person"))
        first, second, third = rng.sample(DUTIES, 3)
        why, again = rng.sample(REASONS, 2)
        out.append(
            f"Section {number}. {thing.capitalize()} and {tool}. On weekdays the duty member must {first} and then "
            f"{second}, {why}. {person} keeps the spare key for this area and lends it for up to "
            f"{rng.randrange(2, 9)} days. When {group} use the space, {third} before they arrive, {again}. "
            f"No more than {rng.randrange(4, 30)} {thing} may leave the building at once, and each loan runs for "
            f"{rng.randrange(7, 36)} days. If something breaks, write down the time, the bench number and what "
            f"happened, then tell {person}. Do not attempt a repair alone.")
    return "\n\n".join(out)


def request(rng, stage, temperature, turns, variant, seed, thinking, model):
    messages = [dict(role="system", content=system_prompt(variant, seed))] if variant is not None else []
    scene = {key: rng.choice(values) for key, values in SLOTS.items()}  # One cast per conversation

    def say(role, *templates):
        messages.append(dict(role=role, content=" ".join(rng.choice(t) for t in templates).format(**scene)))

    say("user", SETTINGS, QUESTIONS)
    for reply, ask in zip(rng.sample(REPLIES, turns - 1), rng.sample(FOLLOWUPS, turns - 1)):
        say("assistant", [reply])
        say("user", [ask])
    messages[-1]["content"] += " " + rng.choice(LENGTHS[stage])
    return dict(model=model, messages=messages, temperature=temperature, max_tokens=CAPS[stage],
                reasoning_effort="high" if thinking else "none", stream=True,
                stream_options={"include_usage": True}, top_k=20, top_p=0.95)


def conversation(body):
    """The prompt without the shared system text. This is what must be unique."""
    return tuple((m["role"], m["content"]) for m in body["messages"] if m["role"] != "system")


def schedule(count=COUNT, seed=MASTER, thinking=False, model="qwen4-35b-a3b"):
    """[(stage, name, body, None)], the same shape as bench.schedule."""
    if count < 60:
        raise ValueError("Use at least 60 prompts, otherwise the sustained subset dominates")
    rng = random.Random(f"heldout:{seed}")
    sustained = max(SUSTAINED, round(count * SUSTAINED / COUNT))
    short = (count - sustained) * 4 // 9
    plan = []
    for stage, size in zip(STAGES, (short, count - sustained - short, sustained)):
        # Temperature, history length and system prompt rotate at different periods inside each stratum.
        plan += [(stage, i, TEMPERATURES[i % 3], 1 + i // 3 % 4, i // 4 % 4 if i % 4 == 1 or i % 8 == 6 else None)
                 for i in range(size)]
    tasks, seen = [], set()
    for stage, i, temperature, turns, variant in plan:
        while True:
            body = request(rng, stage, temperature, turns, variant, seed, thinking, model)
            if conversation(body) not in seen:
                break
        seen.add(conversation(body))
        name = f"{stage}-{i:03}"
        body["seed"] = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:7], 16)
        tasks.append((stage, name, body, None))
    rng.shuffle(tasks)
    return tasks


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def overlap(tasks):
    """Message texts that also occur in prompts.py or in any request built from it."""
    def key(text):
        return " ".join(text.casefold().split())
    known = [getattr(prompts, k) for k in ("FIRST", "SECOND", "THIRD", "FRESH", "CODE", "FORMAT", "CHECKS")]
    known += [m["content"] for suite in ("full", "prefix") for _, _, body, _ in bench.schedule(suite)
              for m in body["messages"]]
    known = set(map(key, strings(known)))
    return sorted({m["content"] for _, _, body, _ in tasks for m in body["messages"] if key(m["content"]) in known})


def manifest(tasks):
    """Order-independent, so a reversed run has the same hash."""
    lines = sorted(json.dumps(body).encode() for _, _, body, _ in tasks)
    count = collections.Counter
    return dict(count=len(tasks), sha256=bench.digest(b"\n".join(lines)),
                strata=dict(count(t[0] for t in tasks)),
                temperatures=dict(count(str(t[2]["temperature"]) for t in tasks)),
                user_turns=dict(count(str(sum(m["role"] == "user" for m in t[2]["messages"])) for t in tasks)),
                system_prompts=sum(t[2]["messages"][0]["role"] == "system" for t in tasks),
                prompt_characters=sum(len(m["content"]) for t in tasks for m in t[2]["messages"]))


def outside_git(path):
    """Generated replies stay out of any Git tree."""
    path = Path(path).resolve()
    if any((folder / ".git").exists() for folder in path.parents):
        raise ValueError(f"{path} is inside a Git tree. Choose an output path outside it.")
    path.parent.mkdir(exist_ok=True, parents=True)
    return path


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["manifest", "run"])
    cli.add_argument("output", type=Path, nargs="?", help="JSON lines file outside Git (run only)")
    cli.add_argument("--port", type=int, help="Loopback port of the server under test (run only)")
    cli.add_argument("--count", type=int, default=COUNT)
    cli.add_argument("--seed", type=int, default=MASTER)
    cli.add_argument("--model", default="qwen4-35b-a3b", help="Part of the request bodies, so it changes the hash")
    cli.add_argument("--thinking", action="store_true", help="Same prompts with reasoning on")
    cli.add_argument("--reverse", action="store_true", help="Send the set in reverse order")
    cli.add_argument("--start-at", type=float, help="CLOCK_MONOTONIC second at which the first request is sent")
    cli.add_argument("--law", help="Sampling law for every request instead of the set's own: temperature,top_k,top_p "
                                   "(for example 1.0,64,1.0). A different experiment: the request hashes change")
    args = cli.parse_args(argv)
    tasks = schedule(args.count, args.seed, args.thinking, args.model)
    if args.law:
        try:
            temperature, top_k, top_p = args.law.split(",")
            law = dict(temperature=float(temperature), top_k=int(top_k), top_p=float(top_p))
        except ValueError:
            cli.error("--law needs temperature,top_k,top_p")
        if not (law["temperature"] > 0 and law["top_k"] >= 1 and 0 < law["top_p"] <= 1):
            cli.error("--law needs temperature > 0, top_k >= 1 and 0 < top_p <= 1")
        for _, _, body, _ in tasks:
            body.update(law)
    if overlap(tasks):
        cli.error("A held-out prompt also occurs in prompts.py")
    print(json.dumps(manifest(tasks), indent=1))
    if args.action == "manifest":
        return
    if args.output is None or args.port is None:
        cli.error("run needs an output path and --port")
    rows = []
    with outside_git(args.output).open("x") as out:
        for i, task in enumerate(reversed(tasks) if args.reverse else tasks):
            row = bench2.run(args.port, *task, start_at=args.start_at if i == 0 else None)
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            print(len(rows), *task[:2], row["n"], row["first_ms"], row["decode"], flush=True)
    for stages in (STAGES, *((stage,) for stage in STAGES)):
        print("+".join(stages), json.dumps(bench2.summarize(rows, stages), indent=1))
    long = [r["n"] for r in rows if r["stage"] == "sustained"]
    print("sustained replies with at least 1,024 tokens:", sum(n >= 1024 for n in long), "/", len(long))


if __name__ == "__main__":
    main()
