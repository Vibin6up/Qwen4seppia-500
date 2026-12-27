"""Reconstruct long-context client inputs offline. Does not contact any server."""
import argparse
import hashlib
import json


# Extended layouts keep the four-client codes and change only the filler length.
SOLO_ROWS = {"solo256": 17039, "solo512": 33423, "solo1m": 66191,
             "solo2m": 129860, "solo3m": 191541}
EXTENDED_ROWS = {**SOLO_ROWS, "pair1m": 66191, "quad512": 33423}
LAYOUTS = {"pair1m": "AB", "quad512": "ABCD",
           "four": "ABCD", "eight": "ABCDEFGH", "mixed": "ABCDEF",
           **{key: "A" for key in SOLO_ROWS}}

DIRECT_EDIT = (
    "Using the latest corrected codes, return the Python assignment CODES = (...) "
    "with integers in ORCHID, JUNIPER, MAPLE order, then a newline and only a flat JSON "
    "object with lowercase keys maple, juniper, orchid in that order and the corresponding integers. "
    "Start directly with CODES. No headings, blank lines, markdown, explanation or tool calls."
)


def example(agent, task, layout="four", *, direct_edit=False):
    """Return a list of chat messages and the expected answer for one client."""
    if layout not in LAYOUTS or agent not in range(len(LAYOUTS[layout])):
        raise ValueError("Unknown client or layout")
    if task not in ("ramp", "read", "correct", "edit"):
        raise ValueError("Unknown client or task")
    if task == "ramp" and (agent != 0 or layout != "four"):
        raise ValueError("Only A in the four-client run used the ramp")

    n = 4436 if task == "ramp" else 17039
    a = 2192671 + 1192671 * agent
    b, c = a + 372549, a + 745098
    workspace = "Workspace"
    if layout in EXTENDED_ROWS:
        n = EXTENDED_ROWS[layout]
    elif layout != "four":
        n = 17039 if layout == "mixed" and agent < 2 else 8769
        a = 1100000 + 500731 * agent
        b, c = a + 132739, a + 265478
        workspace = "hk84 workspace" if layout == "eight" else "hk85 workspace"
    corrected = 9000000 + 157 * agent
    colors = ("blue", "green", "silver", "red", "purple")
    lines = [f"{workspace} {agent}. Read the audit log. The signed records for "
             "ORCHID, JUNIPER and MAPLE are important.\n"]
    inserts = {n // 30: ("ORCHID", a), n // 2: ("JUNIPER", b), n * 29 // 30: ("MAPLE", c)}
    for row in range(n):
        if row in inserts:
            label, value = inserts[row]
            lines.append(f"\nSIGNED RECORD {label} approval code = {value}\n\n")
        lines.append(f"Log {agent}-{row}: {colors[row % 5]} inventory check complete.\n")
    lines.append("Return the three signed seven-digit codes in order ORCHID, JUNIPER, MAPLE. "
                 "Only the codes separated by spaces.")
    messages = [{"role": "user", "content": "".join(lines)}]
    if task in ("ramp", "read"):
        return messages, f"{a} {b} {c}"

    def follow(text):
        # The earlier answer would leak the three values into the most recent context.
        messages.append({"role": "assistant", "content": "Acknowledged."})
        messages.append({"role": "user", "content": text})

    follow(f"Correction: JUNIPER is now {corrected}. Return the current codes in MAPLE, "
           "JUNIPER, ORCHID order. Only the three codes separated by spaces.")
    if task == "correct":
        return messages, f"{c} {corrected} {a}"
    follow(DIRECT_EDIT if direct_edit else
           "Using the corrected codes, output exactly two lines with no markdown or explanations. "
           "Line 1: edit the Python assignment CODES = () to contain the three current integers in "
           "ORCHID, JUNIPER, MAPLE order as a tuple. Line 2: supply only a flat JSON object of "
           'mock lookup arguments with lowercase keys "maple", "juniper", "orchid" and current '
           "integer values. Do not call a tool.")
    args = {"maple": c, "juniper": corrected, "orchid": a}
    return messages, f"CODES = ({a}, {corrected}, {c})\n{json.dumps(args)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=list("ABCDEFGH"))
    parser.add_argument("--layout", choices=LAYOUTS, default="four")
    parser.add_argument("task", choices=["ramp", "read", "correct", "edit"])
    parser.add_argument("--direct-edit", action="store_true",
                        help="Use the explicit edit instruction without numbered labels")
    parser.add_argument("--body", action="store_true", help="Print just the local request JSON")
    args = parser.parse_args()
    i = "ABCDEFGH".index(args.client)
    try:
        messages, expected = example(i, args.task, args.layout, direct_edit=args.direct_edit)
    except ValueError as err:
        parser.error(str(err))
    if args.body:
        print(json.dumps(dict(messages=messages, model="qwen4-35b-a3b", seed=8110+i,
                              max_tokens=192, temperature=0, stream=True,
                              stream_options={"include_usage": True},
                              reasoning_effort="off" if args.layout in EXTENDED_ROWS else "none")))
    else:
        print("messages SHA-256", hashlib.sha256(json.dumps(messages).encode()).hexdigest())
        print("expected answer SHA-256", hashlib.sha256(expected.encode()).hexdigest())


if __name__ == "__main__":
    main()
