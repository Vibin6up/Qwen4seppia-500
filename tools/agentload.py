"""Load generator that counts independently verified coding work. Local servers only.

WARNING. This tool executes model-written code. It does so only inside a bubblewrap
sandbox: no network, a read-only system, a size-limited scratch copy of the task folder,
and limits on CPU time, memory, file size and processes. If bubblewrap is missing or its
self-test fails, the tool refuses to run. There is no unsandboxed fallback.

Concurrent agents take small coding tasks from one fixed order and solve them with file
tools against one or more OpenAI-compatible servers on 127.0.0.1. The harness then runs
hidden tests on a copy of each workspace. Agents never see those tests, and a task counts
only when they pass. What an agent claims about its work is recorded but never trusted.

The tasks are generated from a seed. Each has a reference solution that must pass the
hidden tests, a starting state that must fail them, and a careless solution that passes
the visible tests but must fail the hidden ones. `selfcheck` proves all of this.

  python3 agentload.py selfcheck [--seed S] [--cycles N]
  python3 agentload.py tasks --seed S --out DIR
  python3 agentload.py run --port P [--port Q] --agents N --duration SEC --output OUT.jsonl
  python3 agentload.py summary OUT.jsonl

A second try at failed tasks: `run --only OUT.jsonl --attempt 1 --total-budget SEC` takes the tasks that an ended
run did not verify, with new sampling seeds, and gives each the time its first try left. tools/second_opinion.py
compares such runs.

Jobs on real library code: `run --bank BANK.json` takes them from a file of tools/realjobs.py, each once and in the order of
the file. `--kinds debug,review` selects. Their rows also name category, size, package and `flags`.
"""
import argparse
import collections
import dataclasses
import hashlib
import http.client
import json
import math
import os
import random
import re
import secrets
import selectors
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import bench
import bench2
import qualify
from heldout import MASTER, outside_git

KINDS = ("implement", "fix", "extend", "longedit")
JOB_KINDS = ("debug", "review")     # Jobs on real code from a file of realjobs.py, with --bank
FAILURES = ("hidden-fail", "step-limit", "tool-format", "test-timeouts", "context", "server-error", "timeout")
UNCOUNTED = ("cutoff",)     # Stopped by the harness. Not a finished attempt by the model.


# ---- Sandbox. The only place where task or model-written code runs. ----

BWRAP = "/usr/bin/bwrap"
PYTHON = "/usr/bin/python3"
SCRATCH_BYTES = 64 << 20      # Size of the writable workspace copy, and of /tmp
OUTPUT_BYTES = 1 << 20        # A program that prints more than this is stopped
LIMITS = dict(cpu=10, memory=1 << 30, file=16 << 20, processes=8, files=64)
WALL = 30.0


class SandboxError(Exception):
    """The sandbox itself does not work. Never a verdict about a task."""


# Runs as `python3 -I -B -c`. It sets the limits before any task code is imported. The system
# directories stay ahead of the workspace on sys.path, so a workspace file cannot shadow the
# standard library. Everything a test writes goes to a scratch copy and is thrown away.
PRELUDE = r'''
import json, os, resource, sys
cfg = json.loads(sys.stdin.readline())
with open("/proc/self/oom_score_adj", "w") as f:
    f.write("1000")
for name, value in (("CPU", cfg["cpu"]), ("AS", cfg["memory"]), ("FSIZE", cfg["file"]),
                    ("NPROC", cfg["processes"]), ("NOFILE", cfg["files"]), ("CORE", 0)):
    resource.setrlimit(getattr(resource, "RLIMIT_" + name), (value, value))
def say(tag, data):
    sys.stdout.flush()
    os.write(1, ("\n" + cfg["nonce"] + tag + json.dumps(data) + "\n").encode())
'''
RUNNER = PRELUDE + r'''
import importlib.util, io, shutil, unittest
shutil.copytree("/src", "/work", symlinks=True, dirs_exist_ok=True)
sys.path[:] = [p for p in sys.path if "-packages" not in p] + ["/work"]
say("start", {})
loader = unittest.TestLoader()
if cfg["hidden"]:
    spec = importlib.util.spec_from_file_location("hidden_checks", "/hidden/hidden_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = loader.loadTestsFromModule(module)
else:
    path = list(sys.path)
    suite = loader.discover("/work", "test_*.py", "/work")
    sys.path[:] = path
log = io.StringIO()
result = unittest.TextTestRunner(stream=log).run(suite)
os.write(1, log.getvalue().encode("utf-8", "replace"))
say("end", dict(ran=result.testsRun, bad=len(result.failures) + len(result.errors) + len(result.unexpectedSuccesses),
                skipped=len(result.skipped)))
os._exit(0)
'''
PROBE = PRELUDE + r'''
import socket
say("start", {})
bad = []
for path in ("/probe", "/usr/probe", "/src/probe", "/dev/probe", "/dev/shm/probe", "/etc/probe"):
    try:
        open(path, "w").close()
        bad.append("could write " + path)
    except OSError:
        pass
for path in ("/tmp/probe", "/work/probe"):
    try:
        open(path, "w").close()
    except OSError as error:
        bad.append(f"could not write {path}: {error}")
if [name for _, name in socket.if_nameindex()] not in ([], ["lo"]):
    bad.append("a network interface is visible")
try:
    socket.create_connection(("127.0.0.1", cfg["listener"]), 2).close()
    bad.append("reached a listener on the host")
except OSError:
    pass
if any(os.path.exists(p) for p in ("/home", "/root", "/etc", "/var", "/run", "/sys")):
    bad.append("host directories are visible")
if os.getpid() > 20 or cfg["host_pid"] in [int(p) for p in os.listdir("/proc") if p.isdigit() and int(p) > 20]:
    bad.append("host processes are visible")
if resource.getrlimit(resource.RLIMIT_AS)[1] != cfg["memory"]:
    bad.append("no memory limit")
say("end", dict(bad=bad))
'''


def sandbox_command(source, hidden, code, masks=()):
    """The full bwrap argument list. The report explains each part. `masks` are host paths under /usr that must look empty."""
    command = [BWRAP, "--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-net", "--unshare-uts",
               "--unshare-cgroup", "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
               "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "LC_ALL", "C.UTF-8",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev",
               "--size", str(SCRATCH_BYTES), "--tmpfs", "/tmp", "--size", str(SCRATCH_BYTES), "--tmpfs", "/work",
               "--ro-bind", str(source), "/src"]
    if hidden is not None:
        command += ["--ro-bind", str(hidden), "/hidden"]
    for path in masks:
        if os.path.isdir(path):
            command += ["--size", "4096", "--tmpfs", path, "--remount-ro", path]
        elif os.path.exists(path):
            command += ["--ro-bind", "/dev/null", path]
    return command + ["--remount-ro", "/dev", "--remount-ro", "/", "--chdir", "/work", PYTHON, "-I", "-B", "-c", code]


def sandbox_run(source, hidden=None, code=RUNNER, wall=WALL, limits=None, masks=(), **config):
    """Run code on a folder. Returns {ok, ran, bad, skipped, stopped, output, seconds}."""
    nonce = secrets.token_hex(16)
    config = dict(LIMITS, **(limits or {}), nonce=nonce, hidden=hidden is not None, **config)
    start = time.monotonic()
    try:
        proc = subprocess.Popen(sandbox_command(source, hidden, code, masks), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as error:
        raise SandboxError(f"cannot start {BWRAP}: {error}") from error
    data, stopped = bytearray(), None
    try:
        try:
            proc.stdin.write(json.dumps(config).encode() + b"\n")
            proc.stdin.close()
        except BrokenPipeError:
            pass    # bwrap failed before Python started. The missing start mark reports it below.
        with selectors.DefaultSelector() as ready:
            ready.register(proc.stdout, selectors.EVENT_READ)
            while True:
                left = start + wall - time.monotonic()
                if left <= 0:
                    stopped = "wall-clock timeout"
                    break
                if not ready.select(left):
                    continue
                piece = os.read(proc.stdout.fileno(), 1 << 16)
                if not piece:
                    break
                data += piece
                if len(data) > OUTPUT_BYTES:
                    stopped = "too much output"
                    break
    finally:
        proc.kill()     # The sandbox has its own PID namespace, so everything in it dies too.
        proc.wait()
        proc.stdout.close()
    text = data.decode("utf-8", "replace")
    marks = dict(re.findall(rf"^{nonce}(start|end)(\{{.*\}})$", text, re.M))
    output = re.sub(rf"\n?{nonce}(?:start|end)\{{.*\}}\n?", "", text)
    if "start" not in marks:
        raise SandboxError(f"the sandbox did not start: {stopped or output.strip()[-400:]!r}")
    end = json.loads(marks["end"]) if "end" in marks and not stopped else None
    if end is None and not stopped:
        stopped = "the program ended before the tests did"
    return dict(end or dict(ran=0, bad=0, skipped=0), stopped=stopped, output=output, seconds=time.monotonic() - start,
                ok=bool(end) and not end["bad"] and not end.get("skipped") and end.get("ran", 1) > 0)


def sandbox_selftest():
    """Prove isolation with a probe before anything else runs. Raises SandboxError."""
    import socket
    with tempfile.TemporaryDirectory(prefix="agentload-") as folder, socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        result = sandbox_run(folder, code=PROBE, listener=listener.getsockname()[1], host_pid=os.getpid())
        if not result["ok"]:
            raise SandboxError(f"sandbox self-test failed: {result['bad'] or result['stopped']}")


# ---- Files ----

class ToolError(Exception):
    """A message for the agent. The task goes on."""


class Workspace:
    """File tools for one folder. Every path is checked, and no link is ever followed."""
    MAX_FILE, MAX_FILES, MAX_READ = 1 << 20, 200, 120_000

    def __init__(self, root, files=()):
        self.root = Path(root)
        self.root.mkdir(parents=True)
        for path, text in dict(files).items():
            self.put(path, text)

    def resolve(self, path):
        parts = path.split("/")
        if parts[0] == "." and len(parts) > 1:
            parts = parts[1:]
        if not path or path.startswith("/") or "\0" in path or any(p in ("", ".", "..") for p in parts):
            raise ToolError(f"path not allowed: {path!r}. Use a relative path inside the project, without '..'")
        at = self.root
        for i, part in enumerate(parts):
            at = at / part
            try:
                mode = os.lstat(at).st_mode
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as error:
                raise ToolError(f"path not allowed: {path!r}") from error
            if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ToolError(f"path not allowed: {path!r} goes through a link or special file")
            if i < len(parts) - 1 and not stat.S_ISDIR(mode):
                raise ToolError(f"not a folder: {'/'.join(parts[:i + 1])}")
        return at

    def names(self):
        out = []
        for folder, folders, files in os.walk(self.root, followlinks=False):
            folders.sort()
            out += [(Path(folder) / f).relative_to(self.root).as_posix() for f in files]
        return sorted(out)

    def get(self, path):
        at = self.resolve(path)
        if not at.is_file():
            raise ToolError(f"no such file: {path}. The project holds: {', '.join(self.names()[:40])}")
        try:
            with open(os.open(at, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
                return f.read().decode()
        except (OSError, UnicodeDecodeError) as error:
            raise ToolError(f"cannot read {path} as UTF-8 text") from error

    def put(self, path, text):
        at = self.resolve(path)
        try:
            data = text.encode()
        except UnicodeEncodeError as error:
            raise ToolError("the text is not valid Unicode") from error
        if len(data) > self.MAX_FILE:
            raise ToolError(f"file too large: {len(data)} bytes, limit {self.MAX_FILE}")
        if at.is_dir():
            raise ToolError(f"{path} is a folder")
        if not at.exists() and len(self.names()) >= self.MAX_FILES:
            raise ToolError("too many files")
        try:
            at.parent.mkdir(parents=True, exist_ok=True)
            with open(os.open(at, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644), "wb") as f:
                f.write(data)
        except OSError as error:
            raise ToolError(f"cannot write {path}: {error.strerror}") from error
        return len(data)

    def snapshot(self):
        """{path: text}, the input of the grader."""
        return {name: self.get(name) for name in self.names()}

    # The tools the model can call.

    def list_files(self):
        return "\n".join(f"{name} ({len(split_lines(self.get(name)))} lines)" for name in self.names())

    def read_file(self, path, start_line=None, end_line=None):
        lines = split_lines(self.get(path))
        first, last = 1 if start_line is None else start_line, len(lines) if end_line is None else end_line
        if first < 1 or last < first and lines:
            raise ToolError(f"bad range {first}-{last}: {path} has {len(lines)} lines, counted from 1")
        last, size, shown = min(last, len(lines)), 0, []
        for line in lines[first - 1:last]:
            size += len(line)
            if size > self.MAX_READ:
                break
            shown.append(line)
        end = first + len(shown) - 1
        what = f"lines {first}-{end} of {len(lines)}" if shown else f"no lines in this range, {len(lines)} in the file"
        note = f"[{path}: {what}]\n"
        text = note + "".join(shown)
        if end < last:
            text += f"[cut here: continue with start_line={end + 1}]"
        elif shown and end == len(lines) and not shown[-1].endswith("\n"):
            text += "\n[the file has no newline at its end]"
        return text

    def write_file(self, path, content):
        return f"wrote {self.put(path, content)} bytes to {path}"

    def replace_in_file(self, path, old, new):
        text = self.get(path)
        if not old:
            raise ToolError("old must not be empty")
        count = text.count(old)
        if count != 1:
            where = [text.count("\n", 0, m.start()) + 1 for m in re.finditer(re.escape(old), text)][:8]
            raise ToolError(f"old occurs {count} times in {path}, it must occur exactly once. Nothing was changed." +
                            (f" Lines: {where}. Include more surrounding text." if where else ""))
        self.put(path, text.replace(old, new))
        return f"replaced 1 occurrence at line {text.count(chr(10), 0, text.index(old)) + 1} of {path}"


def split_lines(text):
    """Lines with their ends. Unlike str.splitlines this splits at newlines only."""
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def shorten(text, head=2000, tail=4000):
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail} characters cut ...]\n{text[-tail:]}"


def write_tree(root, files):
    for path, text in files.items():
        at = Path(root) / path
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_bytes(text.encode())


def run_visible(root, masks=()):
    result = sandbox_run(root, masks=masks)
    if not result["ran"] and not result["stopped"]:
        result.update(output="No tests were found.")
    text = shorten(result["output"].replace("/work/", "").strip())
    if result["stopped"]:
        text += f"\n[stopped: {result['stopped']}]"
    return result, ("PASSED\n" if result["ok"] else "FAILED\n") + text


def grade_files(files, hidden, masks=()):
    """Run the hidden tests on a fresh copy of the files. The count of tests must match exactly."""
    with tempfile.TemporaryDirectory(prefix="agentload-") as folder:
        copy, checks = Path(folder) / "copy", Path(folder) / "hidden"
        for root, part in ((copy, files), (checks, hidden)):
            root.mkdir()
            write_tree(root, part)
        result = sandbox_run(copy, checks, masks=masks)
    expected = len(re.findall(r"^    def test_", hidden["hidden_checks.py"], re.M))
    result["ok"] = result["ok"] and result["ran"] == expected
    return result


# ---- Task bank ----

@dataclasses.dataclass
class Task:
    """`solution` and `careless` hold only the files they change. None of the last three is ever shown."""
    id: str
    kind: str
    level: int
    about: str
    prompt: str
    files: dict
    hidden: dict = dataclasses.field(repr=False)
    solution: dict = dataclasses.field(repr=False)
    careless: dict = dataclasses.field(repr=False)

    # Only the jobs of a --bank set these. Without annotations they are no fields, so the hashes of the other tasks stay.
    masks = ()      # Host paths that the sandbox hides
    tags = {}       # More labels for the result row
    scan = None     # Looks for forbidden sources in a conversation

    @property
    def sha(self):
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()

    @property
    def lines(self):
        return sum(len(split_lines(text)) for text in self.files.values())


def fill(text, values):
    """Replace @name@ with its value."""
    return re.sub(r"@(\w+)@", lambda m: str(values[m[1]]), text)


def edit(files, changes):
    """Apply (path, old, new) edits. Each old text must occur once. Returns only the changed files."""
    out = {}
    for path, old, new in changes:
        text = out.get(path, files[path])
        if text.count(old) != 1:
            raise ValueError(f"{path}: {text.count(old)} matches for {old!r}")
        out[path] = text.replace(old, new)
    return out


# ---- implement: one module from a written spec ----
# Each entry: name, level, what it tests, file name, stub, body, careless edits, visible test, hidden test, values(rng).

IMPLEMENT = []


def implement(name, level, about, stub, body, careless, visible, hidden, values):
    IMPLEMENT.append(dict(name=name, level=level, about=about, stub=stub, body=body, careless=careless,
                          visible=visible, hidden=hidden, values=values))


implement(
    "durations", 1, "strict parsing, rejecting near-miss input, inverse formatting",
    r'''"""Durations such as "1h30m".

parse_duration(text) returns whole seconds as an int.
  - The units are d, h, m and s (86400, 3600, 60 and 1 seconds). Each unit appears at most once,
    in that order, after a run of ASCII digits: "2d", "1h30m", "90m", "1d5s". A number may be
    larger than its unit suggests, so "90m" is 5400.
  - A text of ASCII digits only counts @bare@: "45" is @bare45@ seconds.
  - Anything else raises ValueError: an empty text, spaces, signs, decimals, capital letters,
    repeated or misordered units, any text left over.

format_duration(seconds) is the shortest such text with every number smaller than the next larger
unit: 5400 gives "1h30m" and 0 gives "0s". Days have no upper limit. A negative number raises ValueError.
"""


def parse_duration(text):
    raise NotImplementedError


def format_duration(seconds):
    raise NotImplementedError
''',
    r'''import re

UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
SHAPE = re.compile("".join(f"(?:([0-9]+){unit})?" for unit, _ in UNITS))


def parse_duration(text):
    if re.fullmatch("[0-9]+", text):
        return int(text) * @bare_size@
    match = SHAPE.fullmatch(text)
    if not text or not match:
        raise ValueError(f"not a duration: {text!r}")
    return sum(int(number or 0) * size for number, (_, size) in zip(match.groups(), UNITS))


def format_duration(seconds):
    if seconds < 0:
        raise ValueError("negative duration")
    out = ""
    for unit, size in UNITS:
        count, seconds = divmod(seconds, size)
        if count:
            out += f"{count}{unit}"
    return out or "0s"
''',
    [("    match = SHAPE.fullmatch(text)\n    if not text or not match:",
      "    match = re.findall('([0-9]+)([dhms])', text)\n    if not match:"),
     ("sum(int(number or 0) * size for number, (_, size) in zip(match.groups(), UNITS))",
      "sum(int(number) * dict(UNITS)[unit] for number, unit in match)")],
    r'''import unittest

from durations import format_duration, parse_duration


class Examples(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_duration("1h30m"), 5400)
        self.assertEqual(parse_duration("45"), @bare45@)
        with self.assertRaises(ValueError):
            parse_duration("soon")

    def test_format(self):
        self.assertEqual(format_duration(5400), "1h30m")
''',
    r'''import random
import unittest

from durations import format_duration, parse_duration


class Hidden(unittest.TestCase):
    def test_values(self):
        for text, want in (("2d", 172800), ("1d5s", 86405), ("90m", 5400), ("1d2h3m4s", 93784), ("0s", 0),
                           ("0", 0), ("7", 7 * @bare_size@), ("007m", 420), ("100h", 360000)):
            self.assertEqual(parse_duration(text), want, text)

    def test_rejects(self):
        for text in ("", " ", "1h 30m", " 1h", "1h ", "30m1h", "1h1h", "1.5h", "-5", "+5", "h", "1H", "1h30", "5x",
                     "1h30mm", "\u0661h", "\u0665", "5\n", "1h\n", "1h,30m"):
            with self.assertRaises(ValueError, msg=repr(text)):
                parse_duration(text)

    def test_format(self):
        for seconds, want in ((0, "0s"), (59, "59s"), (60, "1m"), (3600, "1h"), (86399, "23h59m59s"), (86400, "1d"),
                              (90061, "1d1h1m1s"), (86400 * 400 + 5, "400d5s")):
            self.assertEqual(format_duration(seconds), want)
        with self.assertRaises(ValueError):
            format_duration(-1)

    def test_round_trip(self):
        rng = random.Random(5)
        for _ in range(300):
            seconds = rng.randrange(10 ** rng.randrange(1, 9))
            self.assertEqual(parse_duration(format_duration(seconds)), seconds)
''',
    lambda rng: (lambda unit: dict(bare={60: "minutes", 1: "seconds", 3600: "hours"}[unit], bare_size=unit,
                                   bare45=45 * unit))(rng.choice([1, 60, 3600])))

implement(
    "allocate", 2, "exact integer arithmetic, tie rule, mirrored negatives",
    r'''"""Split a whole number of cents in proportion to weights.

allocate(total, weights) returns a list of ints, one per weight, whose sum is exactly `total`.
  - Each share starts as total * weight / sum(weights) rounded down.
  - The cents still missing go one each to the shares with the largest discarded fractions.
    Equal fractions: the @tie@ position in the list goes first.
  - A negative total gives the exact mirror image of the positive one:
    allocate(-t, w) == [-x for x in allocate(t, w)].
  - Results are exact for ints of any size.
  - weights are ints. No weights at all, a negative weight, or a sum of zero raises ValueError.
"""


def allocate(total, weights):
    raise NotImplementedError
''',
    r'''def allocate(total, weights):
    whole = sum(weights)
    if not weights or min(weights) < 0 or whole == 0:
        raise ValueError("weights must be non-negative and have a positive sum")
    if total < 0:
        return [-x for x in allocate(-total, weights)]
    shares = [total * w // whole for w in weights]
    order = sorted(range(len(weights)), key=lambda i: (-(total * weights[i] % whole), @sign@i))
    for i in order[:total - sum(shares)]:
        shares[i] += 1
    return shares
''',
    [("    shares = [total * w // whole for w in weights]", "    exact = [total * w / whole for w in weights]\n    shares = [int(x) for x in exact]"),
     ("-(total * weights[i] % whole)", "shares[i] - exact[i]")],
    r'''import unittest

from allocate import allocate


class Examples(unittest.TestCase):
    def test_even(self):
        self.assertEqual(allocate(100, [1, 1, 2]), [25, 25, 50])

    def test_tie(self):
        self.assertEqual(allocate(@tie_total@, [1, 1]), @tie_want@)

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            allocate(5, [])
''',
    r'''import random
import unittest
from fractions import Fraction

from allocate import allocate


def oracle(total, weights):
    exact = [Fraction(total * w, sum(weights)) for w in weights]
    shares = [int(x) for x in exact]
    while sum(shares) < total:
        gaps = [(exact[i] - shares[i], @minus@i) for i in range(len(weights))]
        shares[gaps.index(max(gaps))] += 1
    return shares


class Hidden(unittest.TestCase):
    def test_small(self):
        rng = random.Random(11)
        for _ in range(400):
            weights = [rng.randrange(8) for _ in range(rng.randrange(1, 9))] + [1]
            total = rng.randrange(60)
            self.assertEqual(list(allocate(total, weights)), oracle(total, weights), (total, weights))

    def test_negative(self):
        rng = random.Random(12)
        for _ in range(200):
            weights = [rng.randrange(1, 9) for _ in range(rng.randrange(1, 7))]
            total = rng.randrange(1, 90)
            self.assertEqual(list(allocate(-total, weights)), [-x for x in oracle(total, weights)])

    def test_huge(self):
        rng = random.Random(13)
        for _ in range(50):
            weights = [rng.randrange(1, 10 ** 12) for _ in range(5)]
            total = rng.randrange(10 ** 20, 10 ** 24)
            self.assertEqual(list(allocate(total, weights)), oracle(total, weights))

    def test_zero_weight_gets_nothing(self):
        self.assertEqual(list(allocate(7, [0, 3, 0])), [0, 7, 0])
        self.assertEqual(list(allocate(0, [2, 3])), [0, 0])

    def test_errors(self):
        for weights in ([], [0, 0], [3, -1], [-2]):
            with self.assertRaises(ValueError):
                allocate(5, weights)
''',
    lambda rng: (lambda first, half: dict(tie="lowest" if first else "highest", sign="" if first else "-",
                                          minus="-" if first else "", tie_total=2 * half + 1,
                                          tie_want=[half + 1, half] if first else [half, half + 1]))(
        rng.random() < .5, rng.randrange(3, 40)))

implement(
    "spans", 2, "interval arithmetic, touching edges, invariants after many operations",
    r'''"""A set of whole minutes kept as half-open spans [start, end).

@Class@()
  .add(start, end)      Put the minutes start, start+1, ..., end-1 into the set.
  .remove(start, end)   Take those minutes out. Minutes that are not in the set are ignored.
  .spans()              The set as a sorted list of (start, end) tuples with as few spans as possible.
                        Spans that touch are one span: after add(1, 3) and add(3, 5) it is [(1, 5)].
  .total()              How many minutes are in the set.
  minute in s           Whether one minute is in the set.
add and remove do nothing when start == end and raise ValueError when end < start. Numbers may be
negative. Spans can be very long, so do not store single minutes.
"""


class @Class@:
    pass
''',
    r'''class @Class@:
    def __init__(self):
        self._spans = []

    @staticmethod
    def _check(start, end):
        if end < start:
            raise ValueError("a span cannot end before it starts")
        return start < end

    def add(self, start, end):
        if not self._check(start, end):
            return
        kept = []
        for a, b in self._spans:
            if b < start or end < a:
                kept.append((a, b))
            else:
                start, end = min(a, start), max(b, end)
        self._spans = sorted(kept + [(start, end)])

    def remove(self, start, end):
        if not self._check(start, end):
            return
        kept = []
        for a, b in self._spans:
            kept += [(x, y) for x, y in ((a, min(b, start)), (max(a, end), b)) if x < y]
        self._spans = kept

    def spans(self):
        return list(self._spans)

    def total(self):
        return sum(b - a for a, b in self._spans)

    def __contains__(self, minute):
        return any(a <= minute < b for a, b in self._spans)
''',
    [("if b < start or end < a:", "if b <= start or end <= a:")],
    r'''import unittest

from spans import @Class@


class Examples(unittest.TestCase):
    def test_overlap(self):
        s = @Class@()
        s.add(10, 20)
        s.add(15, 30)
        self.assertEqual(s.spans(), [(10, 30)])
        self.assertIn(29, s)
        self.assertNotIn(30, s)

    def test_remove(self):
        s = @Class@()
        s.add(0, 10)
        s.remove(3, 5)
        self.assertEqual(s.spans(), [(0, 3), (5, 10)])
        self.assertEqual(s.total(), 8)
''',
    r'''import random
import unittest

from spans import @Class@


def runs(minutes):
    out = []
    for m in sorted(minutes):
        if out and out[-1][1] == m:
            out[-1] = (out[-1][0], m + 1)
        else:
            out.append((m, m + 1))
    return out


class Hidden(unittest.TestCase):
    def test_touching(self):
        s = @Class@()
        s.add(1, 3)
        s.add(5, 7)
        s.add(3, 5)
        self.assertEqual(list(s.spans()), [(1, 7)])

    def test_against_plain_set(self):
        rng = random.Random(21)
        for _ in range(60):
            s, plain = @Class@(), set()
            for _ in range(40):
                a = rng.randrange(-30, 30)
                b = a + rng.randrange(12)
                if rng.random() < .6:
                    s.add(a, b)
                    plain |= set(range(a, b))
                else:
                    s.remove(a, b)
                    plain -= set(range(a, b))
                self.assertEqual([tuple(x) for x in s.spans()], runs(plain))
                self.assertEqual(s.total(), len(plain))
                self.assertEqual([m in s for m in range(-32, 45)], [m in plain for m in range(-32, 45)])

    def test_edges(self):
        s = @Class@()
        s.add(4, 4)
        self.assertEqual(list(s.spans()), [])
        for method in (s.add, s.remove):
            with self.assertRaises(ValueError):
                method(5, 4)
        s.add(0, 10 ** 12)
        s.remove(5, 5)
        s.remove(7, 10 ** 12 - 1)
        self.assertEqual(list(s.spans()), [(0, 7), (10 ** 12 - 1, 10 ** 12)])

    def test_result_is_a_copy(self):
        s = @Class@()
        s.add(1, 2)
        s.spans().append((8, 9))
        self.assertEqual(list(s.spans()), [(1, 2)])
''',
    lambda rng: dict(Class=rng.choice(["MinuteSet", "SpanSet", "BusyTime"])))

implement(
    "keepsake", 2, "interacting expiry and eviction rules with an injected clock",
    r'''"""A small cache with a size limit and a time limit.

@Class@(capacity, ttl, clock)
  clock() returns the current time as a number. Never call the real clock. capacity below 1 raises ValueError.
  .put(key, value)          Store a value. It expires `ttl` after this put: it is live while
                            clock() < put time + ttl. Putting an existing key replaces value and expiry.
  .get(key, default=None)   The live value, or default. A get does not extend the expiry.
  len(cache)                The number of live entries.
When a put of a new key finds the cache full, expired entries are dropped first. Only if it is still
full, the least recently used live entry is dropped. Both put and a successful get count as use.
"""


class @Class@:
    pass
''',
    r'''class @Class@:
    def __init__(self, capacity, ttl, clock):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity, self._ttl, self._clock = capacity, ttl, clock
        self._items = {}    # key -> (value, expiry), least recently used first

    def _purge(self):
        now = self._clock()
        self._items = {k: v for k, v in self._items.items() if now < v[1]}

    def put(self, key, value):
        self._purge()
        self._items.pop(key, None)
        if len(self._items) >= self._capacity:
            del self._items[next(iter(self._items))]
        self._items[key] = (value, self._clock() + self._ttl)

    def get(self, key, default=None):
        self._purge()
        if key not in self._items:
            return default
        self._items[key] = self._items.pop(key)
        return self._items[key][0]

    def __len__(self):
        self._purge()
        return len(self._items)
''',
    [("    def put(self, key, value):\n        self._purge()\n", "    def put(self, key, value):\n"),
     ("        self._purge()\n        if key not in self._items:",
      "        if key not in self._items or self._clock() >= self._items[key][1]:"),
     ("        self._purge()\n        return len(self._items)",
      "        return sum(self._clock() < v[1] for v in self._items.values())")],
    r'''import unittest

from keepsake import @Class@


class Examples(unittest.TestCase):
    def test_expiry(self):
        now = [0]
        cache = @Class@(2, @ttl@, lambda: now[0])
        cache.put("a", 1)
        now[0] = @ttl@ - 1
        self.assertEqual(cache.get("a"), 1)
        now[0] = @ttl@
        self.assertEqual(cache.get("a", "gone"), "gone")

    def test_eviction(self):
        cache = @Class@(2, @ttl@, lambda: 0)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(len(cache), 2)
''',
    r'''import random
import unittest

from keepsake import @Class@

TTL = @ttl@


class Model:
    """Slow and literal reading of the spec."""

    def __init__(self, capacity):
        self.capacity, self.rows, self.tick = capacity, [], 0

    def live(self, now):
        return [r for r in self.rows if now < r["put"] + TTL]

    def put(self, now, key, value):
        self.tick += 1
        old = [r for r in self.live(now) if r["key"] == key]
        self.rows = [r for r in self.live(now) if r["key"] != key]
        if not old and len(self.rows) >= self.capacity:
            self.rows.remove(min(self.rows, key=lambda r: r["used"]))
        self.rows.append(dict(key=key, value=value, put=now, used=self.tick))

    def get(self, now, key):
        self.tick += 1
        for r in self.live(now):
            if r["key"] == key:
                r["used"] = self.tick
                return r["value"]
        return "none"


class Hidden(unittest.TestCase):
    def test_expired_goes_before_least_used(self):
        now = [0]
        cache = @Class@(2, TTL, lambda: now[0])
        cache.put("old", 1)
        now[0] = TTL - 1
        cache.put("new", 2)
        cache.get("old")
        now[0] = TTL
        cache.put("next", 3)
        self.assertEqual(cache.get("new"), 2)
        self.assertEqual(len(cache), 2)

    def test_get_does_not_extend(self):
        now = [0]
        cache = @Class@(1, TTL, lambda: now[0])
        cache.put("a", 1)
        for now[0] in range(TTL):
            self.assertEqual(cache.get("a"), 1)
        now[0] = TTL
        self.assertIsNone(cache.get("a"))
        self.assertEqual(len(cache), 0)

    def test_replace_when_full(self):
        cache = @Class@(2, TTL, lambda: 0)
        for key in "abab":
            cache.put(key, key * 2)
        self.assertEqual((cache.get("a"), cache.get("b"), len(cache)), ("aa", "bb", 2))

    def test_none_is_a_value(self):
        cache = @Class@(2, TTL, lambda: 0)
        cache.put("a", None)
        self.assertIsNone(cache.get("a", "default"))

    def test_bad_capacity(self):
        with self.assertRaises(ValueError):
            @Class@(0, TTL, lambda: 0)

    def test_against_model(self):
        rng = random.Random(31)
        for capacity in (1, 2, 3, 5):
            now = [0]
            cache, model = @Class@(capacity, TTL, lambda: now[0]), Model(capacity)
            for step in range(600):
                now[0] += rng.randrange(max(2, TTL // 3))
                key = rng.choice("abcdefg")
                if rng.random() < .5:
                    cache.put(key, step)
                    model.put(now[0], key, step)
                else:
                    self.assertEqual(cache.get(key, "none"), model.get(now[0], key), step)
                self.assertEqual(len(cache), len(model.live(now[0])), step)
''',
    lambda rng: dict(Class=rng.choice(["Keepsake", "ShortMemory", "TimedShelf"]), ttl=rng.randrange(6, 40)))

implement(
    "rulematch", 3, "a small parser: precedence, quoting, errors even in branches not needed",
    r'''"""Match records against text rules such as: level >= 3 @AND@ @NOT@ (owner = 'O''Hara' @OR@ state = 'new')

matches(rule, record) returns True or False. record is a dict with int and str values.

  rule    is  group @OR@ group @OR@ ...
  group   is  part @AND@ part @AND@ ...           (so @AND@ binds tighter than @OR@)
  part    is  @NOT@ part,  or  ( rule ),  or  field op value
  field   is  a letter or _ followed by letters, digits or _
  op      is  one of  = != < <= > >=
  value   is  an integer such as 12 or -3, or text in single quotes. '' inside quotes means one quote.

Spaces between parts are optional. A comparison is False for every op, also for !=, when the record
lacks the field or when the field and the value are not both ints or both strs. Strings compare by
code point. Any other rule text raises ValueError, even when the bad part could not change the result.
"""


def matches(rule, record):
    raise NotImplementedError
''',
    r'''import operator
import re

OPS = {"=": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
TOKEN = re.compile(r"\s*(?:(?P<op>!=|<=|>=|=|<|>)|(?P<mark>[()&|!])|(?P<text>'(?:[^']|'')*')"
                   r"|(?P<number>-?[0-9]+)|(?P<word>[A-Za-z_][A-Za-z0-9_]*))")


def tokens(rule):
    out, at, rule = [], 0, rule.rstrip()
    while at < len(rule):
        match = TOKEN.match(rule, at)
        if not match:
            raise ValueError(f"unexpected text at {at}")
        out.append((match.lastgroup, match[match.lastgroup]))
        at = match.end()
    return out + [("end", "")]


def matches(rule, record):
    items = tokens(rule)

    def take(*wanted):
        if items[0][1] in wanted and items[0][0] in ("mark", "word"):
            return items.pop(0)[1]

    def either():
        value = both()
        while take("@OR@"):
            other = both()
            value = value or other
        return value

    def both():
        value = part()
        while take("@AND@"):
            other = part()
            value = value and other
        return value

    def part():
        if take("@NOT@"):
            return not part()
        if take("("):
            value = either()
            if not take(")"):
                raise ValueError("missing )")
            return value
        (kind, field), (kind2, op), (kind3, text) = (items + [("end", "")] * 2)[:3]
        if kind != "word" or kind2 != "op" or kind3 not in ("text", "number"):
            raise ValueError("expected a comparison")
        del items[:3]
        value = int(text) if kind3 == "number" else text[1:-1].replace("''", "'")
        return field in record and type(record[field]) is type(value) and OPS[op](record[field], value)

    value = either()
    if items[0][0] != "end":
        raise ValueError(f"unexpected {items[0][1]!r}")
    return value
''',
    [('''        value = both()
        while take("@OR@"):
            other = both()
            value = value or other
        return value''', '''        value = part()
        while word := take("@OR@", "@AND@"):
            other = part()
            value = (value or other) if word == "@OR@" else (value and other)
        return value''')],
    r'''import unittest

from rulematch import matches


class Examples(unittest.TestCase):
    def test_compare(self):
        self.assertTrue(matches("size >= 3 @AND@ owner = 'kim'", {"size": 3, "owner": "kim"}))
        self.assertFalse(matches("size != 3", {}))

    def test_group(self):
        self.assertTrue(matches("@NOT@ (a = 1 @OR@ b = 1)", {"a": 2, "b": 3}))

    def test_error(self):
        with self.assertRaises(ValueError):
            matches("size >=", {"size": 1})
''',
    r'''import itertools
import unittest

from rulematch import matches

R = {"n": 5, "s": "O'Hara", "zero": 0, "low": -3, "_x1": 1}


class Hidden(unittest.TestCase):
    def check(self, rule, want):
        self.assertIs(bool(matches(rule, R)), want, rule)

    def test_precedence(self):
        for a, b, c in itertools.product((0, 1), repeat=3):
            record = dict(a=a, b=b, c=c)
            for rule, want in (("a = 1 @OR@ b = 1 @AND@ c = 1", a or (b and c)),
                               ("a = 1 @AND@ b = 1 @OR@ c = 1", (a and b) or c),
                               ("(a = 1 @OR@ b = 1) @AND@ c = 1", (a or b) and c),
                               ("@NOT@ a = 1 @AND@ b = 1", (not a) and b),
                               ("@NOT@ a = 1 @OR@ b = 1 @AND@ @NOT@ c = 1", (not a) or (b and not c)),
                               ("@NOT@ @NOT@ a = 1", a)):
                self.assertEqual(bool(matches(rule, record)), bool(want), (rule, record))

    def test_values(self):
        for rule, want in (("s = 'O''Hara'", True), ("low = -3", True), ("low < 0", True), ("zero = 0", True),
                           ("s > 'A'", True), ("s = ''", False), ("_x1 = 1", True), ("n>=5", True), ("n<=4", False),
                           ("(n=5)", True), ("  n   =   5  ", True), ("s = '( @AND@ '", False), ("n != 4", True)):
            self.check(rule, want)

    def test_missing_and_mixed(self):
        for op in ("=", "!=", "<", "<=", ">", ">="):
            self.check(f"nope {op} 1", False)
            self.check(f"n {op} '5'", False)
            self.check(f"s {op} 5", False)
        self.check("@NOT@ nope = 1", True)

    def test_errors(self):
        for rule in ("", "  ", "n", "n =", "= 5", "n = 5 @AND@", "n = 5 n = 5", "(n = 5", "n = 5)", "n = 'x", "n == 5",
                     "n = 5 @OR@ @OR@ n = 5", "n = m", "5 = n", "n = 5 $", "n = 1.5", "()", "@NOT@", "n = 5 @OR@ (n = )",
                     "n = 4 @AND@ n >", "1n = 5", "n < = 5"):
            with self.assertRaises(ValueError, msg=rule):
                matches(rule, R)
''',
    lambda rng: dict(zip(("AND", "OR", "NOT"), rng.choice([("and", "or", "not"), ("&", "|", "!")]))))

implement(
    "shopfloor", 3, "event simulation: simultaneous completions, tie rules, cycle detection",
    r'''"""Plan jobs on a fixed number of workers.

plan(jobs, workers) returns a list of (start, worker, name) in the order in which jobs start.
jobs maps a name to (duration, priority, [names of jobs that must end first]). Durations are positive ints.

Time starts at 0. At every moment, first all jobs that end at that moment end and free their workers.
Then, while a worker is free and a job is ready, the ready job with the @which@ priority number starts
(equal priorities: alphabetical by name) on the free worker with the lowest number. Workers are
numbered from 0. A job is ready when every job it depends on has ended. Workers never wait on purpose.

ValueError: workers below 1, a dependency that is not in jobs, or jobs that wait for each other in a circle.
"""


def plan(jobs, workers):
    raise NotImplementedError
''',
    r'''import heapq


def plan(jobs, workers):
    waiting = {name: set(needs) for name, (_, _, needs) in jobs.items()}
    if workers < 1 or any(need not in jobs for needs in waiting.values() for need in needs):
        raise ValueError("no workers or an unknown dependency")
    done, running, free, now, out, jobs_on = set(), [], list(range(workers)), 0, [], {}
    while waiting:
        ready = sorted((n for n in waiting if waiting[n] <= done), key=lambda n: (@sign@jobs[n][1], n))
        for name in ready[:len(free)]:
            worker = heapq.heappop(free)
            del waiting[name]
            heapq.heappush(running, (now + jobs[name][0], worker))
            jobs_on[worker] = name
            out.append((now, worker, name))
        if not running:
            raise ValueError("jobs wait for each other")
        now = running[0][0]
        while running and running[0][0] == now:
            _, worker = heapq.heappop(running)
            done.add(jobs_on[worker])
            heapq.heappush(free, worker)
    return out
''',
    [("while running and running[0][0] == now:", "if running:")],
    r'''import unittest

from shopfloor import plan


class Examples(unittest.TestCase):
    def test_chain(self):
        jobs = {"cut": (3, 1, []), "sew": (2, 1, ["cut"])}
        self.assertEqual(plan(jobs, 2), [(0, 0, "cut"), (3, 0, "sew")])

    def test_priority(self):
        jobs = {"a": (2, 1, []), "b": (2, 9, [])}
        self.assertEqual([name for _, _, name in plan(jobs, 1)], @order@)

    def test_circle(self):
        with self.assertRaises(ValueError):
            plan({"a": (1, 1, ["b"]), "b": (1, 1, ["a"])}, 1)
''',
    r'''import random
import unittest

from shopfloor import plan


def slow(jobs, workers):
    """Minute by minute, straight from the spec."""
    busy, ended, started, out, now = {}, set(), set(), [], 0
    while len(started) < len(jobs):
        for worker in [w for w, (end, _) in busy.items() if end == now]:
            ended.add(busy.pop(worker)[1])
        while True:
            ready = [(@sign@jobs[n][1], n) for n in jobs if n not in started and all(d in ended for d in jobs[n][2])]
            free = [w for w in range(workers) if w not in busy]
            if not ready or not free:
                break
            name = min(ready)[1]
            busy[free[0]] = (now + jobs[name][0], name)
            started.add(name)
            out.append((now, free[0], name))
        now += 1
    return out


class Hidden(unittest.TestCase):
    def test_simultaneous_ends(self):
        jobs = {"a": (2, 5, []), "b": (2, 5, []), "x": (1, @bad@, ["a"]), "y": (1, @good@, ["b"])}
        self.assertEqual([tuple(row) for row in plan(jobs, 2)], [(0, 0, "a"), (0, 1, "b"), (2, 0, "y"), (2, 1, "x")])

    def test_random(self):
        rng = random.Random(41)
        for _ in range(150):
            names = [f"j{i}" for i in range(rng.randrange(1, 12))]
            rng.shuffle(names)
            jobs = {n: (rng.randrange(1, 5), rng.randrange(3), rng.sample(names[:i], min(i, rng.randrange(3))))
                    for i, n in enumerate(names)}
            workers = rng.randrange(1, 4)
            self.assertEqual([tuple(row) for row in plan(jobs, workers)], slow(jobs, workers), (jobs, workers))

    def test_errors(self):
        one = {"a": (1, 1, [])}
        for jobs, workers in ((one, 0), ({"a": (1, 1, ["zz"])}, 1), ({"a": (1, 1, ["a"])}, 1),
                              ({"s": (1, 1, []), "a": (1, 1, ["c", "s"]), "b": (1, 1, ["a"]), "c": (1, 1, ["b"])}, 3)):
            with self.assertRaises(ValueError):
                plan(jobs, workers)

    def test_empty(self):
        self.assertEqual(list(plan({}, 2)), [])

    def test_input_is_not_changed(self):
        jobs = {"a": (1, 1, []), "b": (1, 1, ["a"])}
        plan(jobs, 1)
        self.assertEqual(jobs, {"a": (1, 1, []), "b": (1, 1, ["a"])})
''',
    lambda rng: (lambda high: dict(which="highest" if high else "lowest", sign="-" if high else "",
                                   order=["b", "a"] if high else ["a", "b"], good=9 if high else 1,
                                   bad=1 if high else 9))(rng.random() < .5))


# ---- fix and extend: small projects ----
# `defects` turn the correct project into a broken one. Each has its own failing visible test and a
# careless repair. `feature` extends the correct project in two files. The hidden suite of the project
# runs for every task, so a repair or a feature that breaks something else also fails.

PROJECTS = []


def project(**parts):
    PROJECTS.append(parts)


project(
    name="depot", level=1,
    values=lambda rng: dict(pkg=rng.choice(["depot", "stockroom", "storehouse"]), tray=rng.choice([6, 8, 12]),
                            pallet=rng.choice([240, 480]), tier=rng.choice([20, 50]), tax=rng.choice([7, 19, 21])),
    files={
        "@pkg@/__init__.py": '"""Stock, holds and invoices for a small storehouse."""\n',
        "@pkg@/units.py": r'''"""Pack sizes and money helpers. All money is whole cents."""

PACKS = {"single": 1, "tray": @tray@, "pallet": @pallet@}


def to_units(count, pack="single"):
    """The number of single units in `count` packs."""
    if pack not in PACKS:
        raise ValueError(f"unknown pack {pack!r}")
    if count < 0:
        raise ValueError("a count cannot be negative")
    return count * PACKS[pack]


def split_packs(units):
    """The fewest packs that hold exactly `units`, as {pack: count} without zero counts."""
    out = {}
    for pack, size in sorted(PACKS.items(), key=lambda item: -item[1]):
        count, units = divmod(units, size)
        if count:
            out[pack] = count
    return out


def percent_of(cents, percent):
    """`percent` percent of `cents`, rounded to the nearest cent. Exactly half a cent rounds up."""
    return (cents * percent + 50) // 100
''',
        "@pkg@/store.py": r'''"""Stock on hand and what is held for orders."""
from .units import to_units


class Shortage(Exception):
    """Not enough free stock. `skus` lists the affected items in alphabetical order."""

    def __init__(self, skus):
        super().__init__(f"not enough stock: {', '.join(skus)}")
        self.skus = skus


class Store:
    def __init__(self):
        self._stock = {}
        self._holds = {}

    def receive(self, sku, count, pack="single"):
        self._stock[sku] = self._stock.get(sku, 0) + to_units(count, pack)

    def on_hand(self, sku):
        return self._stock.get(sku, 0)

    def available(self, sku):
        """Stock that no order holds."""
        return self.on_hand(sku) - sum(held.get(sku, 0) for held in self._holds.values())

    def hold(self, order, lines):
        """Hold stock for an order. lines is a list of (sku, units), and a sku may appear more than once.

        Holds of one order add up. Either every line is held or, with Shortage, none is.
        """
        need = {}
        for sku, units in lines:
            need[sku] = need.get(sku, 0) + units
        short = sorted(sku for sku, units in need.items() if units > self.available(sku))
        if short:
            raise Shortage(short)
        held = self._holds.setdefault(order, {})
        for sku, units in need.items():
            held[sku] = held.get(sku, 0) + units

    def release(self, order):
        """Give up the holds of an order. Unknown orders are ignored."""
        self._holds.pop(order, None)

    def ship(self, order):
        """Take everything held for the order out of stock. Returns {sku: units}."""
        held = self._holds.pop(order)
        for sku, units in held.items():
            self._stock[sku] -= units
        return held
''',
        "@pkg@/invoice.py": r'''"""Prices with quantity tiers, and invoices."""
from .units import percent_of


class PriceList:
    """prices maps a sku to [(minimum units, cents per unit), ...] in rising order of the minimum."""

    def __init__(self, prices):
        self._prices = prices

    def unit_price(self, sku, units):
        """The price per unit when `units` are bought together. All units get the same price."""
        best = None
        for minimum, cents in self._prices[sku]:
            if units >= minimum:
                best = cents
        if best is None:
            raise ValueError(f"{sku} is not sold in quantities of {units}")
        return best

    def line_total(self, sku, units):
        return units * self.unit_price(sku, units) if units else 0


def invoice(shipped, prices, tax_percent=@tax@):
    """Totals in cents for {sku: units}. Tax is computed once, on the net sum."""
    net = sum(prices.line_total(sku, units) for sku, units in shipped.items())
    tax = percent_of(net, tax_percent)
    return {"net": net, "tax": tax, "total": net + tax}
''',
        "@pkg@/report.py": r'''"""Plain text output."""
from .units import split_packs


def money(cents):
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100}.{abs(cents) % 100:02}"


def packing_list(shipped):
    """One line per sku in alphabetical order, with the packs to pick."""
    lines = []
    for sku in sorted(shipped):
        packs = " + ".join(f"{count} {pack}" for pack, count in split_packs(shipped[sku]).items())
        lines.append(f"{sku}: {packs or 'nothing'}")
    return "\n".join(lines)
''',
        "test_basic.py": r'''import unittest

from @pkg@.invoice import PriceList, invoice
from @pkg@.report import money, packing_list
from @pkg@.store import Shortage, Store
from @pkg@.units import split_packs, to_units


class Basic(unittest.TestCase):
    def test_packs(self):
        self.assertEqual(to_units(2, "tray"), 2 * @tray@)
        self.assertEqual(split_packs(@pallet@ + @tray@ + 1), {"pallet": 1, "tray": 1, "single": 1})

    def test_store(self):
        store = Store()
        store.receive("bolt", 1, "tray")
        store.hold("o1", [("bolt", 4)])
        self.assertEqual(store.available("bolt"), @tray@ - 4)
        with self.assertRaises(Shortage):
            store.hold("o2", [("bolt", @tray@)])
        self.assertEqual(store.ship("o1"), {"bolt": 4})
        self.assertEqual(store.on_hand("bolt"), @tray@ - 4)

    def test_invoice(self):
        prices = PriceList({"bolt": [(1, 100), (@tier@, 80)]})
        self.assertEqual(invoice({"bolt": 2}, prices, 10), {"net": 200, "tax": 20, "total": 220})

    def test_report(self):
        self.assertEqual(money(-1205), "-12.05")
        self.assertEqual(packing_list({"nut": 1, "bolt": @tray@}), "bolt: 1 tray\nnut: 1 single")


if __name__ == "__main__":
    unittest.main()
'''},
    hidden=r'''import unittest

from @pkg@.invoice import PriceList, invoice
from @pkg@.report import money, packing_list
from @pkg@.store import Shortage, Store
from @pkg@.units import percent_of, split_packs, to_units


class Project(unittest.TestCase):
    def store(self, **stock):
        store = Store()
        for sku, count in stock.items():
            store.receive(sku, count)
        return store

    def test_percent(self):
        for cents in list(range(0, 1300, 7)) + [10 ** 17 + 50, 10 ** 19 + 49]:
            for percent in (1, 5, 7, 19, 50, 100):
                whole, rest = divmod(cents * percent, 100)
                self.assertEqual(percent_of(cents, percent), whole + (rest >= 50), (cents, percent))

    def test_repeated_lines_add_up(self):
        store = self.store(a=20, b=5)
        store.hold("o", [("a", 4), ("b", 1), ("a", 3)])
        store.hold("o", [("a", 2)])
        self.assertEqual(store.available("a"), 11)
        self.assertEqual(store.ship("o"), {"a": 9, "b": 1})
        self.assertEqual((store.on_hand("a"), store.on_hand("b")), (11, 4))

    def test_shortage_holds_nothing(self):
        store = self.store(a=10, b=5)
        for lines in ([("a", 6), ("a", 6)], [("a", 2), ("b", 6)], [("b", 5), ("a", 5), ("b", 1), ("a", 6)]):
            with self.assertRaises(Shortage) as caught:
                store.hold("o", lines)
            self.assertEqual((store.available("a"), store.available("b")), (10, 5), lines)
        self.assertEqual(caught.exception.skus, ["a", "b"])

    def test_exact_fit_and_release(self):
        store = self.store(a=10)
        store.hold("o", [("a", 4), ("a", 6)])
        self.assertEqual(store.available("a"), 0)
        store.release("o")
        store.release("unknown")
        self.assertEqual(store.available("a"), 10)

    def test_tiers(self):
        prices = PriceList({"a": [(1, 100), (@tier@, 80)], "b": [(5, 9)]})
        self.assertEqual([prices.line_total("a", n) for n in (0, 1, @tier@ - 1, @tier@)],
                         [0, 100, 100 * (@tier@ - 1), 80 * @tier@])
        with self.assertRaises(ValueError):
            prices.line_total("b", 4)
        self.assertEqual(invoice({"a": 1, "b": 5}, prices, 10), {"net": 145, "tax": 15, "total": 160})

    def test_text(self):
        self.assertEqual((money(5), money(-5), money(123456)), ("0.05", "-0.05", "1234.56"))
        self.assertEqual(packing_list({"z": 0, "y": @pallet@ * 2 + 3}), "y: 2 pallet + 3 single\nz: nothing")
        self.assertEqual(split_packs(0), {})
        for bad in ((1, "crate"), (-1, "tray")):
            with self.assertRaises(ValueError):
                to_units(*bad)
''',
    defects=[
        dict(name="rounding", about="wrong rounding in a helper, seen in an invoice",
             broken=[("@pkg@/units.py", "return (cents * percent + 50) // 100", "return round(cents * percent / 100)")],
             careless=[("@pkg@/units.py", "return (cents * percent + 50) // 100", "return -(-cents * percent // 100)")],
             test=("test_tax.py", r'''import unittest

from @pkg@.invoice import PriceList, invoice


class Tax(unittest.TestCase):
    def test_half_a_cent_rounds_up(self):
        prices = PriceList({"washer": [(1, 50)]})
        self.assertEqual(invoice({"washer": 1}, prices, 5), {"net": 50, "tax": 3, "total": 53})
        self.assertEqual(invoice({"washer": 5}, prices, 5)["tax"], 13)
''')),
        dict(name="repeats", about="repeated order lines are lost, and the repair must stay all-or-nothing",
             broken=[("@pkg@/store.py", '''        need = {}
        for sku, units in lines:
            need[sku] = need.get(sku, 0) + units
''', "        need = dict(lines)\n")],
             careless=[("@pkg@/store.py", '''        need = {}
        for sku, units in lines:
            need[sku] = need.get(sku, 0) + units
        short = sorted(sku for sku, units in need.items() if units > self.available(sku))
        if short:
            raise Shortage(short)
        held = self._holds.setdefault(order, {})
        for sku, units in need.items():
            held[sku]''', '''        held = self._holds.setdefault(order, {})
        for sku, units in lines:
            if units > self.available(sku):
                raise Shortage([sku])
            held[sku]''')],
             test=("test_orders.py", r'''import unittest

from @pkg@.store import Shortage, Store


class Orders(unittest.TestCase):
    def test_same_item_on_two_lines(self):
        store = Store()
        store.receive("hinge", 10)
        store.hold("o7", [("hinge", 4), ("hinge", 3)])
        self.assertEqual(store.ship("o7"), {"hinge": 7})

    def test_two_lines_exceed_the_stock(self):
        store = Store()
        store.receive("hinge", 10)
        with self.assertRaises(Shortage):
            store.hold("o8", [("hinge", 6), ("hinge", 6)])
'''))],
    feature=dict(
        name="returns", about="customer returns in store.py and credit notes in invoice.py that re-price the kept units",
        prompt="""Add customer returns to the package @pkg@.
1. In @pkg@/store.py add Store.take_back(order, sku, units). It puts units of a shipped order back into stock. An order can return at most what it shipped of that sku, over all its returns together. If there is not that much left to return, or the order never shipped, or units is below 1, raise ValueError and change nothing. If one order ships more than once, its shipments add up.
2. In @pkg@/invoice.py add credit_note(shipped, returned, prices, tax_percent=@tax@, fee_percent=0). Both dicts map sku to units. The credit is the invoice total of what was shipped minus the invoice total of what the customer keeps, because keeping fewer units can lose a quantity tier. From that credit subtract a fee of fee_percent percent of it, rounded like tax. Return the cents to pay back as an int. The result can be negative. If more is returned than was shipped of any sku, raise ValueError.
Do not change existing behaviour. test_returns.py has examples.""",
        solution=[("@pkg@/store.py", "        self._holds = {}\n", "        self._holds = {}\n        self._shipped = {}\n"),
                  ("@pkg@/store.py", '''            self._stock[sku] -= units
        return held
''', '''            self._stock[sku] -= units
            self._shipped[order, sku] = self._shipped.get((order, sku), 0) + units
        return held

    def take_back(self, order, sku, units):
        """Put units of a shipped order back into stock, at most what it shipped."""
        left = self._shipped.get((order, sku), 0)
        if not 1 <= units <= left:
            raise ValueError(f"order {order} can return {left} of {sku}, not {units}")
        self._shipped[order, sku] = left - units
        self._stock[sku] += units
'''),
                  ("@pkg@/invoice.py", '''    return {"net": net, "tax": tax, "total": net + tax}
''', '''    return {"net": net, "tax": tax, "total": net + tax}


def credit_note(shipped, returned, prices, tax_percent=@tax@, fee_percent=0):
    """Cents to pay back. The units that are kept are priced again."""
    kept = dict(shipped)
    for sku, units in returned.items():
        kept[sku] = kept.get(sku, 0) - units
        if kept[sku] < 0:
            raise ValueError(f"more {sku} returned than shipped")
    credit = invoice(shipped, prices, tax_percent)["total"] - invoice(kept, prices, tax_percent)["total"]
    return credit - percent_of(credit, fee_percent)
''')],
        careless=[("@pkg@/invoice.py", 'invoice(shipped, prices, tax_percent)["total"] - invoice(kept, prices, tax_percent)["total"]',
                   'invoice(returned, prices, tax_percent)["total"]')],
        test=("test_returns.py", r'''import unittest

from @pkg@.invoice import PriceList, credit_note
from @pkg@.store import Store


class Returns(unittest.TestCase):
    def test_take_back(self):
        store = Store()
        store.receive("lamp", 9)
        store.hold("o1", [("lamp", 5)])
        store.ship("o1")
        store.take_back("o1", "lamp", 2)
        self.assertEqual(store.available("lamp"), 6)
        with self.assertRaises(ValueError):
            store.take_back("o1", "lamp", 4)

    def test_credit(self):
        prices = PriceList({"lamp": [(1, 1000)]})
        self.assertEqual(credit_note({"lamp": 5}, {"lamp": 2}, prices, 10), 2200)
        self.assertEqual(credit_note({"lamp": 5}, {"lamp": 2}, prices, 10, fee_percent=15), 1870)
'''),
        hidden=r'''

class Returns(unittest.TestCase):
    def test_take_back_limits(self):
        store = Store()
        store.receive("a", 10)
        store.hold("o", [("a", 3)])
        for order, units in (("o", 1), ("x", 1)):
            with self.assertRaises(ValueError):
                store.take_back(order, "a", units)
        store.ship("o")
        store.hold("o", [("a", 2)])
        store.ship("o")
        for units in (0, -1, 6):
            with self.assertRaises(ValueError):
                store.take_back("o", "a", units)
        with self.assertRaises(ValueError):
            store.take_back("o", "b", 1)
        store.take_back("o", "a", 4)
        with self.assertRaises(ValueError):
            store.take_back("o", "a", 2)
        store.take_back("o", "a", 1)
        self.assertEqual(store.on_hand("a"), 10)

    def test_ship_result_is_unchanged(self):
        store = Store()
        store.receive("a", 4)
        store.hold("o", [("a", 3)])
        shipped = store.ship("o")
        store.take_back("o", "a", 1)
        self.assertEqual(shipped, {"a": 3})

    def test_credit_reprices_the_rest(self):
        from @pkg@.invoice import credit_note
        prices = PriceList({"a": [(1, 100), (@tier@, 80)], "b": [(1, 33)]})
        shipped = {"a": @tier@, "b": 3}
        self.assertEqual(credit_note(shipped, {"a": 1}, prices, 0), 80 * @tier@ - 100 * (@tier@ - 1))
        self.assertEqual(credit_note(shipped, {"b": 3}, prices, 0), 99)
        self.assertEqual(credit_note(shipped, dict(shipped), prices, 0), 80 * @tier@ + 99)
        self.assertEqual(credit_note(shipped, {}, prices, 0, 50), 0)
        self.assertEqual(credit_note({"b": 3}, {"b": 1}, prices, 0, 50), 16)
        want = invoice(shipped, prices)["total"] - invoice({"a": @tier@, "b": 1}, prices)["total"]
        self.assertEqual(credit_note(shipped, {"b": 2}, prices), want)
        self.assertEqual(shipped, {"a": @tier@, "b": 3})
        for returned in ({"b": 4}, {"c": 1}):
            with self.assertRaises(ValueError):
                credit_note(shipped, returned, prices)
'''))

project(
    name="alarms", level=2,
    values=lambda rng: dict(pkg=rng.choice(["alarms", "watchpost", "nightowl"]), within=rng.choice([30, 60, 90]),
                            cool=rng.choice([100, 200, 300]), field=rng.choice(["host", "region", "tenant"])),
    files={
        "@pkg@/__init__.py": '"""Turn log lines into alerts."""\n',
        "@pkg@/record.py": r'''"""One log line: `<seconds> <LEVEL> <service> key=value key="quoted value"`."""
import re
from dataclasses import dataclass, field

LEVELS = ("DEBUG", "INFO", "WARN", "ERROR", "FATAL")     # from harmless to severe
PAIR = re.compile(r'\s*(\w+)=(?:"([^"]*)"|([^\s"]+))')


@dataclass(frozen=True)
class Record:
    ts: int
    level: str
    service: str
    fields: dict = field(default_factory=dict)


def at_least(level, minimum):
    """Whether `level` is as severe as `minimum` or more severe."""
    return LEVELS.index(level) >= LEVELS.index(minimum)


def parse_line(line):
    """Return a Record. Raises ValueError for anything malformed."""
    parts = line.strip().split(None, 3)
    if len(parts) < 3 or not parts[0].isdigit() or parts[1] not in LEVELS:
        raise ValueError(f"bad log line: {line!r}")
    rest, fields, at = parts[3] if len(parts) == 4 else "", {}, 0
    while at < len(rest):
        match = PAIR.match(rest, at)
        if not match:
            raise ValueError(f"bad field in log line: {rest[at:]!r}")
        fields[match[1]] = match[2] if match[2] is not None else match[3]
        at = match.end()
    return Record(int(parts[0]), parts[1], parts[2], fields)
''',
        "@pkg@/window.py": r'''"""Counting events in a sliding time window."""
from collections import deque


class Window:
    """Counts the events of the last `seconds` seconds. Times must not decrease."""

    def __init__(self, seconds):
        self._seconds = seconds
        self._times = deque()

    def add(self, ts):
        """Record one event and return how many lie in (ts - seconds, ts]."""
        self._times.append(ts)
        while self._times[0] <= ts - self._seconds:
            self._times.popleft()
        return len(self._times)
''',
        "@pkg@/rules.py": r'''"""Rules and the monitor that applies them."""
from dataclasses import dataclass

from .record import at_least
from .window import Window


@dataclass(frozen=True)
class Rule:
    """Alert when `count` records of one group come within `within` seconds.

    level: the least severe level that counts. service: only this service, or "*" for all.
    Records are grouped by service: every service has its own count and its own cooldown.
    cooldown: after an alert, the same rule stays silent for the same group for this many seconds.
    Records that arrive during the silence still count.
    """
    name: str
    level: str
    service: str = "*"
    count: int = 1
    within: int = 60
    cooldown: int = 0


@dataclass(frozen=True)
class Alert:
    rule: str
    group: str
    ts: int
    count: int


class Monitor:
    def __init__(self, rules):
        self._rules = list(rules)
        self._windows = {}
        self._quiet_until = {}

    def feed(self, record):
        """Process one record. Returns the alerts it causes, in the order of the rules."""
        alerts = []
        for rule in self._rules:
            if not at_least(record.level, rule.level) or rule.service not in ("*", record.service):
                continue
            key = (rule.name, record.service)
            if key not in self._windows:
                self._windows[key] = Window(rule.within)
            count = self._windows[key].add(record.ts)
            if count >= rule.count and record.ts >= self._quiet_until.get(key, 0):
                self._quiet_until[key] = record.ts + rule.cooldown
                alerts.append(Alert(rule.name, record.service, record.ts, count))
        return alerts
''',
        "@pkg@/rulefile.py": r'''"""Read rules from text, one per line:

    crashes: level=ERROR service=api count=3 within=60 cooldown=120

Only level is required. Empty lines and lines that start with # are ignored.
"""
from .record import LEVELS
from .rules import Rule

NUMBERS = ("count", "within", "cooldown")
WORDS = ("level", "service")


def parse_rule(line):
    name, colon, rest = line.partition(":")
    options = {}
    for item in rest.split():
        key, equals, value = item.partition("=")
        if not equals or not value or key not in NUMBERS + WORDS or key in options:
            raise ValueError(f"bad option {item!r}")
        options[key] = int(value) if key in NUMBERS else value
    if not colon or not name.strip() or options.get("level") not in LEVELS:
        raise ValueError(f"bad rule: {line!r}")
    return Rule(name.strip(), **options)


def parse_rules(text):
    lines = (line.strip() for line in text.splitlines())
    rules = [parse_rule(line) for line in lines if line and not line.startswith("#")]
    if len({rule.name for rule in rules}) != len(rules):
        raise ValueError("two rules have the same name")
    return rules
''',
        "@pkg@/digest.py": r'''"""Run a whole log and describe the alerts."""
from .record import parse_line
from .rulefile import parse_rules
from .rules import Monitor


def run(rule_text, log_text):
    """All alerts for a log, in order."""
    monitor = Monitor(parse_rules(rule_text))
    return [alert for line in log_text.splitlines() if line.strip() for alert in monitor.feed(parse_line(line))]


def describe(alerts):
    return "\n".join(f"{a.ts} {a.rule} {a.group} ({a.count})" for a in alerts)
''',
        "test_basic.py": r'''import unittest

from @pkg@.digest import describe, run
from @pkg@.record import parse_line


class Basic(unittest.TestCase):
    def test_parse(self):
        record = parse_line('12 WARN api @field@=a7 note="disk is full"')
        self.assertEqual((record.ts, record.level, record.service), (12, "WARN", "api"))
        self.assertEqual(record.fields, {"@field@": "a7", "note": "disk is full"})

    def test_threshold(self):
        rules = "burst: level=ERROR count=3 within=@within@"
        log = "1 ERROR api\n2 INFO api\n3 ERROR api\n4 ERROR api"
        self.assertEqual(describe(run(rules, log)), "4 burst api (3)")

    def test_cooldown(self):
        rules = "any: level=ERROR cooldown=10"
        log = "1 ERROR api\n5 ERROR api\n11 ERROR api"
        self.assertEqual([a.ts for a in run(rules, log)], [1, 11])


if __name__ == "__main__":
    unittest.main()
'''},
    hidden=r'''import unittest

from @pkg@.digest import describe, run
from @pkg@.record import LEVELS, Record, at_least, parse_line
from @pkg@.rulefile import parse_rules
from @pkg@.rules import Alert, Monitor, Rule
from @pkg@.window import Window


class Project(unittest.TestCase):
    def test_levels(self):
        for i, a in enumerate(LEVELS):
            for j, b in enumerate(LEVELS):
                self.assertIs(bool(at_least(a, b)), i >= j, (a, b))

    def test_level_in_rules(self):
        for minimum, want in (("DEBUG", 5), ("INFO", 4), ("WARN", 3), ("ERROR", 2), ("FATAL", 1)):
            log = "\n".join(f"{i} {level} api" for i, level in enumerate(LEVELS))
            self.assertEqual(len(run(f"r: level={minimum}", log)), want, minimum)

    def test_window_edges(self):
        window = Window(10)
        self.assertEqual([window.add(t) for t in (0, 5, 9, 10, 15, 15)], [1, 2, 3, 3, 3, 4])

    def test_counts_are_per_service(self):
        log = "\n".join(f"{i} ERROR {s}" for i, s in enumerate(["a", "b", "a", "b", "a"]))
        self.assertEqual(run("r: level=ERROR count=3 within=@within@", log), [Alert("r", "a", 4, 3)])

    def test_cooldown_is_per_rule_and_service(self):
        rules = "one: level=ERROR cooldown=@cool@\ntwo: level=WARN cooldown=@cool@"
        log = f"1 ERROR a\n2 ERROR b\n3 ERROR a\n4 WARN c\n5 ERROR c\n{1 + @cool@} ERROR a"
        self.assertEqual(describe(run(rules, log)), "\n".join([
            "1 one a (1)", "1 two a (1)", "2 one b (1)", "2 two b (1)", "4 two c (1)", "5 one c (1)",
            f"{1 + @cool@} one a ({1 if @cool@ >= 60 else 3})", f"{1 + @cool@} two a (1)"]))

    def test_silence_still_counts(self):
        rule = Rule("r", "ERROR", count=2, within=100, cooldown=20)
        monitor = Monitor([rule])
        seen = [monitor.feed(Record(t, "ERROR", "a")) for t in (0, 1, 5, 21)]
        self.assertEqual([[a.count for a in alerts] for alerts in seen], [[], [2], [], [4]])

    def test_service_filter(self):
        self.assertEqual(len(run("r: level=INFO service=api", "1 INFO api\n2 INFO web\n3 FATAL api")), 2)

    def test_rule_errors(self):
        for text in ("r level=ERROR", "r: count=2", "r: level=LOUD", "r: level=ERROR colour=red", "r: level=ERROR count=",
                     "r: level=ERROR level=WARN", ": level=ERROR", "r: level=ERROR\nr: level=WARN", "r: level=ERROR count=x"):
            with self.assertRaises(ValueError, msg=text):
                parse_rules(text)
        self.assertEqual(parse_rules("# note\n\n r: level=WARN "), [Rule("r", "WARN")])

    def test_line_errors(self):
        for line in ("", "x ERROR a", "1 LOUD a", "1 ERROR", '1 ERROR a b="c', "1 ERROR a b"):
            with self.assertRaises(ValueError, msg=line):
                parse_line(line)
        self.assertEqual(parse_line('1 INFO a b="" c=d=e').fields, {"b": "", "c": "d=e"})
''',
    defects=[
        dict(name="mixed", about="state shared between services, the count must be per rule and per service",
             broken=[("@pkg@/rules.py", '''            if key not in self._windows:
                self._windows[key] = Window(rule.within)
            count = self._windows[key].add(record.ts)''', '''            if rule.name not in self._windows:
                self._windows[rule.name] = Window(rule.within)
            count = self._windows[rule.name].add(record.ts)''')],
             careless=[("@pkg@/rules.py", '''            if key not in self._windows:
                self._windows[key] = Window(rule.within)
            count = self._windows[key].add(record.ts)''', '''            if self._windows.get(rule.name, (None,))[0] != record.service:
                self._windows[rule.name] = (record.service, Window(rule.within))
            count = self._windows[rule.name][1].add(record.ts)''')],
             test=("test_services.py", r'''import unittest

from @pkg@.digest import run


class Services(unittest.TestCase):
    def test_two_services_do_not_add_up(self):
        log = "1 ERROR api\n2 ERROR web\n3 ERROR api\n4 ERROR web"
        self.assertEqual(run("burst: level=ERROR count=3 within=@within@", log), [])
''')),
        dict(name="severity", about="severity compared as text, the cause is one module away from the symptom",
             broken=[("@pkg@/record.py", "return LEVELS.index(level) >= LEVELS.index(minimum)",
                      "return level in LEVELS and level >= minimum")],
             careless=[("@pkg@/record.py", "return LEVELS.index(level) >= LEVELS.index(minimum)",
                        'return level == minimum or level in ("ERROR", "FATAL")')],
             test=("test_severity.py", r'''import unittest

from @pkg@.digest import run


class Severity(unittest.TestCase):
    def test_errors_meet_a_warn_rule(self):
        log = "1 INFO api\n2 WARN api\n3 ERROR api"
        self.assertEqual([a.ts for a in run("noisy: level=WARN", log)], [2, 3])
'''))],
    feature=dict(
        name="grouping", about="a new rule option read in rulefile.py and applied in rules.py, with records that lack the field",
        prompt="""Rules in the package @pkg@ always group records by service. Add an option to group by any field of the log line.
1. In @pkg@/rules.py give Rule a last attribute `by`, default "service". With by="service" nothing changes. With any other value, the group is the value of that field in record.fields: every value has its own count and its own cooldown, whatever the service, and Alert.group is that value. A record without the field is ignored by that rule.
2. In @pkg@/rulefile.py accept the option by=NAME.
Do not change existing behaviour. test_grouping.py has examples.""",
        solution=[("@pkg@/rules.py", "    cooldown: int = 0\n", '    cooldown: int = 0\n    by: str = "service"\n'),
                  ("@pkg@/rules.py", "            key = (rule.name, record.service)\n",
                   '''            group = record.service if rule.by == "service" else record.fields.get(rule.by)
            if group is None:
                continue
            key = (rule.name, group)
'''),
                  ("@pkg@/rules.py", "Alert(rule.name, record.service, record.ts, count)", "Alert(rule.name, group, record.ts, count)"),
                  ("@pkg@/rulefile.py", 'WORDS = ("level", "service")', 'WORDS = ("level", "service", "by")')],
        careless=[("@pkg@/rules.py", '''record.fields.get(rule.by)
            if group is None:
                continue
''', 'record.fields.get(rule.by, "")\n')],
        test=("test_grouping.py", r'''import unittest

from @pkg@.digest import describe, run


class Grouping(unittest.TestCase):
    def test_group_by_field(self):
        log = "1 ERROR api @field@=x\n2 ERROR web @field@=x\n3 ERROR api @field@=y"
        self.assertEqual(describe(run("hot: level=ERROR count=2 by=@field@", log)), "2 hot x (2)")
'''),
        hidden=r'''

class Grouping(unittest.TestCase):
    def test_missing_field_is_ignored(self):
        log = "1 ERROR a\n2 ERROR a\n3 ERROR a @field@=x\n4 ERROR a"
        self.assertEqual(run("r: level=ERROR by=@field@", log), [Alert("r", "x", 3, 1)])

    def test_empty_value_is_a_group(self):
        self.assertEqual(run("r: level=ERROR by=@field@", '1 ERROR a @field@=""'), [Alert("r", "", 1, 1)])

    def test_cooldown_per_value(self):
        log = "1 ERROR a @field@=x\n2 ERROR b @field@=x\n3 ERROR a @field@=y\n12 ERROR c @field@=x"
        self.assertEqual([(a.ts, a.group) for a in run("r: level=ERROR cooldown=11 by=@field@", log)],
                         [(1, "x"), (3, "y"), (12, "x")])

    def test_a_field_named_service_changes_nothing(self):
        for option in ("", " by=service"):
            alerts = run("r: level=ERROR count=2" + option, "1 ERROR a service=q\n2 ERROR a service=z\n3 ERROR b service=q")
            self.assertEqual(alerts, [Alert("r", "a", 2, 2)])

    def test_with_filter_and_other_rules(self):
        rules = "f: level=ERROR service=a count=2 by=@field@\ng: level=WARN count=2"
        log = "1 ERROR a @field@=x\n2 ERROR b @field@=x\n3 ERROR a @field@=x"
        self.assertEqual(run(rules, log), [Alert("f", "x", 3, 2), Alert("g", "a", 3, 2)])

    def test_rule_object(self):
        self.assertEqual(Rule("r", "WARN").by, "service")
        self.assertEqual(parse_rules("r: level=WARN by=zone"), [Rule("r", "WARN", by="zone")])
        with self.assertRaises(ValueError):
            parse_rules("r: level=WARN by=a by=b")
'''))

project(
    name="leaflet", level=2,
    values=lambda rng: dict(pkg=rng.choice(["leaflet", "inkwell", "postcard"]), var=rng.choice(["item", "row", "guest"])),
    files={
        "@pkg@/__init__.py": r'''"""A small text template language.

{{ user.name | upper }}              a value, with optional filters
{% if user.admin %} .. {% else %} .. {% end %}
{% for x in user.items %} .. {% end %}
"""
from .render import render

__all__ = ["render"]
''',
        "@pkg@/lexer.py": r'''"""Split a template into (kind, text, line number) parts."""
import re

PART = re.compile(r"(\{\{.*?\}\}|\{%.*?%\})", re.S)


class TemplateError(Exception):
    """The template text is wrong."""


def split(source):
    """kind is "text", "value" or "tag". Values and tags come without their brackets."""
    line = 1
    for piece in PART.split(source):
        if piece.startswith("{{") and piece.endswith("}}"):
            yield "value", piece[2:-2].strip(), line
        elif piece.startswith("{%") and piece.endswith("%}"):
            yield "tag", piece[2:-2].strip(), line
        elif piece:
            yield "text", piece, line
        line += piece.count("\n")
''',
        "@pkg@/parse.py": r'''"""Build a tree of nodes.

A node is one of
  ("text", text)
  ("value", expression)
  ("if", expression, nodes, else nodes)
  ("for", name, expression, nodes)
An expression is (path, filters): a tuple of names, and a list of (filter name, argument or None).
"""
import re

from .lexer import TemplateError, split

PATH = re.compile(r"\w+(?:\.\w+)*")


def expression(text, line):
    path, *filters = [part.strip() for part in text.split("|")]
    if not PATH.fullmatch(path):
        raise TemplateError(f"line {line}: bad expression {text!r}")
    out = []
    for item in filters:
        name, colon, argument = item.partition(":")
        out.append((name.strip(), argument.strip() if colon else None))
    return tuple(path.split(".")), out


class Parser:
    def __init__(self, source):
        self._parts = list(split(source))

    def block(self, *stops):
        """Nodes up to one of the tags in `stops`. Returns (nodes, tag that ended the block)."""
        nodes = []
        while self._parts:
            kind, text, line = self._parts.pop(0)
            if kind == "text":
                nodes.append(("text", text))
            elif kind == "value":
                nodes.append(("value", expression(text, line)))
            elif text in stops:
                return nodes, text
            else:
                nodes.append(self.tag(text, line))
        if stops:
            raise TemplateError(f"missing {' or '.join(stops)}")
        return nodes, None

    def tag(self, text, line):
        word, _, rest = text.partition(" ")
        if word == "if":
            condition = expression(rest.strip(), line)
            then, stop = self.block("else", "end")
            other = self.block("end")[0] if stop == "else" else []
            return "if", condition, then, other
        if word == "for":
            match = re.fullmatch(r"(\w+)\s+in\s+(.+)", rest.strip())
            if not match:
                raise TemplateError(f"line {line}: bad loop {text!r}")
            return "for", match[1], expression(match[2], line), self.block("end")[0]
        raise TemplateError(f"line {line}: unknown tag {text!r}")


def parse(source):
    return Parser(source).block()[0]
''',
        "@pkg@/filters.py": r'''"""Filters take the plain value and an optional argument text."""


def _text(value):
    return "" if value is None else str(value)


FILTERS = {
    "upper": lambda value, argument: _text(value).upper(),
    "trim": lambda value, argument: _text(value).strip(),
    "length": lambda value, argument: len(value or ""),
    "first": lambda value, argument: _text(value)[:int(argument)],
    "default": lambda value, argument: argument if value in (None, "") else value,
    "join": lambda value, argument: (argument or "").join(map(_text, value or ())),
}
''',
        "@pkg@/render.py": r'''"""Render a template with a context.

Values are escaped for HTML after all filters have run, so filters always see the plain value.
The pseudo filter `raw` turns escaping off for one value. Names that do not exist are empty.
A loop variable exists only inside its loop. The context of the caller is never changed.
"""
import html

from .filters import FILTERS
from .lexer import TemplateError
from .parse import parse


def lookup(context, path):
    value = context
    for name in path:
        if isinstance(value, dict):
            value = value.get(name)
        elif isinstance(value, (list, tuple)) and name.isdigit() and int(name) < len(value):
            value = value[int(name)]
        else:
            return None
    return value


def evaluate(expression, context):
    """The value after all filters, and whether it must be escaped."""
    path, filters = expression
    value, escape = lookup(context, path), True
    for name, argument in filters:
        if name == "raw":
            escape = False
        elif name in FILTERS:
            value = FILTERS[name](value, argument)
        else:
            raise TemplateError(f"unknown filter {name!r}")
    return value, escape


def run(nodes, context):
    out = []
    for node in nodes:
        if node[0] == "text":
            out.append(node[1])
        elif node[0] == "value":
            value, escape = evaluate(node[1], context)
            text = "" if value is None else str(value)
            out.append(html.escape(text) if escape else text)
        elif node[0] == "if":
            out.append(run(node[2] if evaluate(node[1], context)[0] else node[3], context))
        else:
            for item in evaluate(node[2], context)[0] or ():
                out.append(run(node[3], {**context, node[1]: item}))
    return "".join(out)


def render(source, context=None):
    return run(parse(source), dict(context or {}))
''',
        "test_basic.py": r'''import unittest

from @pkg@ import render


class Basic(unittest.TestCase):
    def test_values(self):
        self.assertEqual(render("Hi {{ user.name }}{{ nope }}!", {"user": {"name": "Bo"}}), "Hi Bo!")
        self.assertEqual(render("{{ a }}", {"a": "<b>"}), "&lt;b&gt;")
        self.assertEqual(render("{{ xs | join:, }}", {"xs": [1, 2]}), "1,2")

    def test_if(self):
        source = "{% if ok %}yes{% else %}no{% end %}"
        self.assertEqual([render(source, {"ok": x}) for x in (True, False)], ["yes", "no"])

    def test_for(self):
        self.assertEqual(render("{% for @var@ in xs %}<{{ @var@ }}>{% end %}", {"xs": [1, 2]}), "<1><2>")


if __name__ == "__main__":
    unittest.main()
'''},
    hidden=r'''import unittest

from @pkg@ import render
from @pkg@.lexer import TemplateError


class Project(unittest.TestCase):
    def check(self, source, want, **context):
        self.assertEqual(render(source, context), want, source)

    def test_filters_see_plain_values(self):
        self.check("{{ a | upper }}", "A&amp;B &lt;", a="a&b <")
        self.check("{{ a | length }}", "3", a="a&b")
        self.check("{{ a | first:2 }}", "&lt;b", a="<b>")
        self.check("{{ a | upper | trim }}", "&quot;X&quot;", a=' "x" ')
        self.check("{{ a | join:& }}", "1&amp;&lt;", a=[1, "<"])
        self.check("{{ a | default:<none> }}", "&lt;none&gt;")

    def test_escaping(self):
        self.check("{{ a }}{{ a | raw }}{{ a | raw | upper }}{{ a | upper | raw }}", "&amp;&&&", a="&")
        self.check("&<{{ a }}", "&<&#x27;", a="'")
        self.check("{{ a }}{{ b }}", "0False", a=0, b=False)

    def test_loop_scope(self):
        self.check("{{ @var@ }}{% for @var@ in xs %}{{ @var@ }}{% end %}{{ @var@ }}", "o12o", xs=[1, 2], @var@="o")
        self.check("{% for x in xs %}{% end %}[{{ x }}]", "[]", xs=[1])
        self.check("{% for x in xs %}{% for x in ys %}{{ x }}{% end %}{{ x }};{% end %}", "ab1;ab2;", xs=[1, 2], ys="ab")
        self.check("{% for x in xs %}{% for y in x %}{{ y }}{% end %}{{ y }}|{% end %}", "12|3|",
                   xs=[[1, 2], [3]])

    def test_caller_context_is_unchanged(self):
        context = {"xs": [1, 2], "x": "keep"}
        render("{% for x in xs %}{{ x }}{% end %}", context)
        self.assertEqual(context, {"xs": [1, 2], "x": "keep"})

    def test_structure(self):
        self.check("{% if a %}{% if b %}1{% else %}2{% end %}{% else %}3{% end %}", "2", a=1)
        self.check("{% if a | length %}y{% end %}", "", a=[])
        self.check("{% for x in none %}y{% end %}", "")
        self.check("{{ a.1.b }}{{ a.7 }}{{ a.b }}", "z", a=[0, {"b": "z"}])
        self.check("a\n{{ a }}\n", "a\n\n")

    def test_errors(self):
        for source in ("{% if a %}", "{% for x xs %}{% end %}", "{% end %}", "{% what %}", "{{ a b }}", "{{ }}",
                       "{{ a | nope }}", "{% if a %}{% else %}{% else %}{% end %}"):
            with self.assertRaises(TemplateError, msg=source):
                render(source, {})
''',
    defects=[
        dict(name="scope", about="a loop writes into the shared context, a repair must also restore outer names",
             broken=[("@pkg@/render.py", '''                out.append(run(node[3], {**context, node[1]: item}))
''', '''                context[node[1]] = item
                out.append(run(node[3], context))
''')],
             careless=[("@pkg@/render.py", '''                out.append(run(node[3], {**context, node[1]: item}))
''', '''                context[node[1]] = item
                out.append(run(node[3], context))
                context.pop(node[1], None)
''')],
             test=("test_scope.py", r'''import unittest

from @pkg@ import render


class Scope(unittest.TestCase):
    def test_variable_ends_with_the_loop(self):
        source = "{% for @var@ in xs %}{{ @var@ }}{% end %}[{{ @var@ }}]"
        self.assertEqual(render(source, {"xs": [1, 2]}), "12[]")
''')),
        dict(name="escape", about="escaping at the wrong stage, a repair must not escape twice",
             broken=[("@pkg@/render.py", "    value, escape = lookup(context, path), True\n", '''    value, escape = lookup(context, path), ("raw", None) not in filters
    if escape and isinstance(value, str):
        value = html.escape(value)
'''),
                     ("@pkg@/render.py", '''            escape = False
''', '''            continue
'''),
                     ("@pkg@/render.py", "out.append(html.escape(text) if escape else text)", "out.append(text)")],
             careless=[("@pkg@/render.py", "            value = FILTERS[name](value, argument)\n",
                        '''            value = FILTERS[name](value, argument)
            if ("raw", None) not in filters:
                value = html.escape(str(value))
'''),
                       ("@pkg@/render.py", "html.escape(text) if escape else text", "html.escape(text) if escape and not node[1][1] else text")],
             test=("test_escape.py", r'''import unittest

from @pkg@ import render


class Escape(unittest.TestCase):
    def test_filter_then_escape(self):
        self.assertEqual(render("{{ a | upper }}", {"a": "salt & ink"}), "SALT &amp; INK")
        self.assertEqual(render("{{ a | first:3 }}", {"a": "a<b>c"}), "a&lt;b")
'''))],
    feature=dict(
        name="loops", about="else blocks for loops in parse.py and loop counters in render.py, with nested loops and repeated items",
        prompt="""Extend the loops of the template package @pkg@.
1. {% for x in xs %} .. {% else %} .. {% end %}: the else part is rendered once, and only when xs is empty or missing. It is optional.
2. Inside a loop body the name `loop` holds loop.index (counting from 1), loop.first and loop.last (True or False). In nested loops `loop` belongs to the innermost loop, and after the inner loop it is the outer one again. The else part does not get a new `loop`.
The changes belong in @pkg@/parse.py and @pkg@/render.py. Do not change existing behaviour. test_loops.py has examples.""",
        solution=[("@pkg@/parse.py", '("for", name, expression, nodes)', '("for", name, expression, nodes, else nodes)'),
                  ("@pkg@/parse.py", '''            return "for", match[1], expression(match[2], line), self.block("end")[0]
''', '''            body, stop = self.block("else", "end")
            other = self.block("end")[0] if stop == "else" else []
            return "for", match[1], expression(match[2], line), body, other
'''),
                  ("@pkg@/render.py", '''            for item in evaluate(node[2], context)[0] or ():
                out.append(run(node[3], {**context, node[1]: item}))
''', '''            items = list(evaluate(node[2], context)[0] or ())
            for i, item in enumerate(items):
                loop = {"index": i + 1, "first": i == 0, "last": i == len(items) - 1}
                out.append(run(node[3], {**context, "loop": loop, node[1]: item}))
            if not items:
                out.append(run(node[4], context))
''')],
        careless=[("@pkg@/render.py", '"last": i == len(items) - 1', '"last": item == items[-1]')],
        test=("test_loops.py", r'''import unittest

from @pkg@ import render


class Loops(unittest.TestCase):
    def test_else(self):
        source = "{% for x in xs %}{{ x }}{% else %}none{% end %}"
        self.assertEqual([render(source, {"xs": xs}) for xs in ([1, 2], [])], ["12", "none"])

    def test_counters(self):
        source = "{% for x in xs %}{{ loop.index }}{{ x }}{% if loop.last %}.{% else %}, {% end %}{% end %}"
        self.assertEqual(render(source, {"xs": "abc"}), "1a, 2b, 3c.")
'''),
        hidden=r'''

class Loops(unittest.TestCase):
    def check(self, source, want, **context):
        self.assertEqual(render(source, context), want, source)

    def test_repeated_items(self):
        self.check("{% for x in xs %}{% if loop.first %}<{% end %}{{ x }}{% if loop.last %}>{% end %}{% end %}", "<777>", xs=[7, 7, 7])

    def test_nested(self):
        self.check("{% for a in xs %}{% for b in ys %}{{ loop.index }}{% end %}:{{ loop.index }}{{ loop.last }} {% end %}",
                   "123:1False 123:2True ", xs=[0, 0], ys=[0, 0, 0])

    def test_else_forms(self):
        source = "{% for x in xs %}{{ x }}{% else %}{{ e }}{% end %}"
        self.check(source, "E", e="E")
        self.check(source, "E", e="E", xs=[])
        self.check(source, "0", e="E", xs=[0])
        self.check("{% for x in xs %}{% for y in x %}{{ y }}{% else %}-{{ loop.index }}{% end %}{% end %}", "-1ab-3", xs=["", "ab", ""])
        self.check("{% for x in xs %}{% if x %}1{% else %}0{% end %}{% else %}none{% end %}", "10", xs=[1, 0])

    def test_loop_name(self):
        self.check("{{ loop }}{% for x in xs %}{{ loop.index }}{% end %}{{ loop }}", "o1o", xs=[5], loop="o")
        self.check("{% for x in xs %}{% end %}[{{ loop.index }}]", "[]", xs=[5])

    def test_else_errors(self):
        for source in ("{% for x in xs %}{% else %}", "{% for x in xs %}{% else %}{% else %}{% end %}"):
            with self.assertRaises(TemplateError):
                render(source, {})
'''))

project(
    name="railcard", level=3,
    values=lambda rng: dict(pkg=rng.choice(["railcard", "ferryline", "tramway"]), change=rng.choice([4, 5, 6]),
                            base=rng.choice([150, 180, 220])),
    files={
        "@pkg@/__init__.py": '"""Timetables, connections and fares."""\n',
        "@pkg@/clock.py": r'''"""Times of day. Inside the package a time is a number of minutes after midnight of the first day."""
DAY = 24 * 60


def minutes(text):
    """ "07:05" gives 425. Raises ValueError for anything that is not HH:MM."""
    hours, colon, rest = text.partition(":")
    if not (colon and len(hours) == len(rest) == 2 and (hours + rest).isdigit()):
        raise ValueError(f"bad time {text!r}")
    if int(hours) > 23 or int(rest) > 59:
        raise ValueError(f"bad time {text!r}")
    return int(hours) * 60 + int(rest)


def show(minute):
    """The reverse of minutes. Later days get a suffix: "00:10+1"."""
    day, rest = divmod(minute, DAY)
    return f"{rest // 60:02}:{rest % 60:02}" + (f"+{day}" if day else "")


def unroll(stops):
    """Turn the times of one trip into (arrive, depart) pairs of minutes that never decrease.

    Each text is "HH:MM", or "HH:MM/HH:MM" for arrival and departure. A time of day that is earlier
    than the time before it belongs to the next day. A trip may last several days.
    """
    out, last = [], 0
    for text in stops:
        arrive, slash, depart = text.partition("/")
        pair = []
        for part in (arrive, depart if slash else arrive):
            minute = minutes(part)
            while minute < last:
                minute += DAY
            last = minute
            pair.append(minute)
        out.append(tuple(pair))
    return out
''',
        "@pkg@/network.py": r'''"""The timetable as a list of hops between neighbouring stops."""
from dataclasses import dataclass

from .clock import unroll


@dataclass(frozen=True)
class Hop:
    trip: str
    origin: str
    target: str
    depart: int
    arrive: int


class Network:
    """`change` is the number of minutes needed to change from one trip to another."""

    def __init__(self, change=@change@):
        self.change = change
        self.hops = []

    def add_trip(self, trip, stops):
        """stops is a list of (station, time text). See clock.unroll for the times."""
        if len(stops) < 2 or any(hop.trip == trip for hop in self.hops):
            raise ValueError(f"trip {trip!r} is too short or exists already")
        times = unroll([text for _, text in stops])
        for i in range(len(stops) - 1):
            self.hops.append(Hop(trip, stops[i][0], stops[i + 1][0], times[i][1], times[i + 1][0]))
''',
        "@pkg@/search.py": r'''"""Earliest arrival."""


def earliest(network, origin, target, start):
    """The earliest way to be at `target` when you are at `origin` at minute `start`.

    Returns (arrival minute, [trips in the order they are used]) or None. Changing to another trip
    takes network.change minutes. Boarding the first trip takes no time, and neither does staying
    on a trip while it stops. Hops are scanned in order of departure.
    """
    reached = {origin: (start, ())}
    aboard = {}
    for hop in sorted(network.hops, key=lambda hop: (hop.depart, hop.arrive)):
        if hop.trip not in aboard:
            if hop.origin not in reached:
                continue
            ready, trips = reached[hop.origin]
            if trips:
                ready += network.change
            if ready > hop.depart:
                continue
            aboard[hop.trip] = trips + (hop.trip,)
        if hop.target not in reached or hop.arrive < reached[hop.target][0]:
            reached[hop.target] = (hop.arrive, aboard[hop.trip])
    if target not in reached:
        return None
    arrive, trips = reached[target]
    return arrive, list(trips)
''',
        "@pkg@/fares.py": r'''"""Fares in cents, and the text for one journey."""
from .clock import show
from .search import earliest

BASE = @base@
PER_CHANGE = 40


def fare(trips):
    """A base fare plus a fee for every change. No trip, no fare."""
    return BASE + PER_CHANGE * (len(trips) - 1) if trips else 0


def journey(network, origin, target, start):
    found = earliest(network, origin, target, start)
    if found is None:
        return f"{origin} - {target}: no connection"
    arrive, trips = found
    return f"{origin} - {target}: {show(arrive)} via {' > '.join(trips) or 'nothing'}, {fare(trips)} cents"
''',
        "test_basic.py": r'''import unittest

from @pkg@.clock import minutes, show
from @pkg@.fares import journey
from @pkg@.network import Network
from @pkg@.search import earliest


class Basic(unittest.TestCase):
    def setUp(self):
        self.net = Network()
        self.net.add_trip("R1", [("Aar", "08:00"), ("Bex", "08:30")])
        self.net.add_trip("R2", [("Bex", "08:50"), ("Cam", "09:10")])

    def test_clock(self):
        self.assertEqual((minutes("07:05"), show(1450)), (425, "00:10+1"))

    def test_change(self):
        self.assertEqual(earliest(self.net, "Aar", "Cam", minutes("07:55")), (550, ["R1", "R2"]))
        self.assertIsNone(earliest(self.net, "Aar", "Cam", minutes("08:01")))

    def test_text(self):
        self.assertEqual(journey(self.net, "Aar", "Cam", 0), f"Aar - Cam: 09:10 via R1 > R2, {@base@ + 40} cents")


if __name__ == "__main__":
    unittest.main()
'''},
    hidden=r'''import unittest

from @pkg@.clock import minutes, show, unroll
from @pkg@.fares import fare, journey
from @pkg@.network import Network
from @pkg@.search import earliest

C = @change@


def at(minute):
    return f"{minute // 60:02}:{minute % 60:02}"


class Project(unittest.TestCase):
    def net(self, **trips):
        net = Network()
        for name, stops in trips.items():
            net.add_trip(name, [tuple(stop.split("@")) for stop in stops.split()])
        return net

    def test_unroll(self):
        self.assertEqual(unroll(["23:50", "00:10", "00:40"]), [(1430, 1430), (1450, 1450), (1480, 1480)])
        self.assertEqual(unroll(["22:00", "06:00", "23:00", "05:00"]), [(m, m) for m in (1320, 1800, 2820, 3180)])
        self.assertEqual(unroll(["10:00", "23:58/00:03", "00:03/00:03", "00:01"]), [(600, 600), (1438, 1443), (1443, 1443), (2881, 2881)])

    def test_overnight_connection(self):
        net = self.net(N="A@23:30 B@23:55/00:05 C@00:45 D@01:30", M=f"C@{'23:00'} E@23:20")
        self.assertEqual(earliest(net, "A", "D", 0), (1530, ["N"]))
        self.assertEqual(show(1530), "01:30+1")

    def test_change_time(self):
        for wait, want in ((C - 1, None), (C, (600 + C + 5, ["P", "Q"]))):
            net = self.net(P="A@09:00 B@10:00", Q=f"B@{at(600 + wait)} D@{at(600 + wait + 5)}")
            self.assertEqual(earliest(net, "A", "D", 0), want, wait)

    def test_no_change_time_at_the_start(self):
        self.assertEqual(earliest(self.net(P="A@09:00 B@10:00"), "A", "B", 540), (600, ["P"]))

    def test_staying_aboard_after_a_faster_arrival(self):
        # X reaches B before T, too late to change to T, but whoever sits in T stays there.
        net = self.net(X="A@09:10 B@09:59", T="A@09:00 B@10:00/10:01 D@10:30")
        self.assertEqual(earliest(net, "A", "D", 0), (630, ["T"]))
        self.assertEqual(earliest(net, "A", "B", 0), (599, ["X"]))

    def test_order_of_input_does_not_matter(self):
        net = self.net(Z="B@11:00 D@12:00", Y=f"B@10:30 D@{'11:30'}", P="A@09:00 B@10:00")
        self.assertEqual(earliest(net, "A", "D", 0), (690, ["P", "Y"]))

    def test_small_cases(self):
        net = self.net(P="A@09:00 B@10:00")
        self.assertEqual(earliest(net, "A", "A", 77), (77, []))
        self.assertIsNone(earliest(net, "B", "A", 0))
        self.assertEqual((fare([]), fare(["a"]), fare(["a", "b", "c"])), (0, @base@, @base@ + 80))
        self.assertEqual(journey(net, "B", "A", 0), "B - A: no connection")
        for bad in ("7:05", "24:00", "10:60", "10-30", "", "1a:00"):
            with self.assertRaises(ValueError):
                minutes(bad)
        for name, stops in (("P", [("A", "01:00"), ("B", "02:00")]), ("Q", [("A", "01:00")])):
            with self.assertRaises(ValueError):
                net.add_trip(name, stops)
''',
    defects=[
        dict(name="aboard", about="through passengers need no change time, the obvious patch misses a faster parallel trip",
             broken=[("@pkg@/search.py", "        if hop.trip not in aboard:\n            if", "        if True:\n            if"),
                     ("@pkg@/search.py", "            aboard[hop.trip] = trips + (hop.trip,)",
                      "            aboard[hop.trip] = trips if hop.trip in trips else trips + (hop.trip,)")],
             careless=[("@pkg@/search.py", "        if hop.trip not in aboard:\n            if", "        if True:\n            if"),
                       ("@pkg@/search.py", "            if trips:\n", "            if trips and trips[-1] != hop.trip:\n"),
                       ("@pkg@/search.py", "            aboard[hop.trip] = trips + (hop.trip,)",
                        "            aboard[hop.trip] = trips if hop.trip in trips else trips + (hop.trip,)")],
             test=("test_through.py", r'''import unittest

from @pkg@.network import Network
from @pkg@.search import earliest


class Through(unittest.TestCase):
    def test_short_stop(self):
        net = Network()
        net.add_trip("R5", [("Aar", "10:00"), ("Bex", "10:20/10:21"), ("Cam", "10:40")])
        self.assertEqual(earliest(net, "Aar", "Cam", 590), (640, ["R5"]))
''')),
        dict(name="midnight", about="times after midnight, a repair must also cover trips longer than a day",
             broken=[("@pkg@/clock.py", '''            minute = minutes(part)
            while minute < last:
                minute += DAY
            last = minute
''', '''            minute = minutes(part)
            earlier, last = last, minute
            if minute < earlier:
                minute += DAY
''')],
             careless=[("@pkg@/clock.py", '''            while minute < last:
                minute += DAY
            last = minute
''', '''            if minute < last:
                minute += DAY
            last = last or minute
''')],
             test=("test_night.py", r'''import unittest

from @pkg@.clock import unroll


class Night(unittest.TestCase):
    def test_after_midnight(self):
        self.assertEqual(unroll(["23:50", "00:10", "00:40"]), [(1430, 1430), (1450, 1450), (1480, 1480)])
'''))],
    feature=dict(
        name="closures", about="closed stations in network.py and search.py, passing through must stay possible",
        prompt="""Stations of the package @pkg@ can be closed for part of the day.
1. In @pkg@/network.py add Network.close(station, start, end) with times as "HH:MM" texts of the first day, and Network.is_closed(station, minute). A closure covers start <= minute < end. A station can have several closures. If end is not later than start, raise ValueError.
2. In @pkg@/search.py make earliest respect closures: nobody can board a trip at a station that is closed at the departure minute, and nobody can leave a trip at a station that is closed at the arrival minute. Trips still run through a closed station, and passengers who stay aboard are not affected. Someone who got off before the closure may wait inside and board after it. Being at `origin` at the start is always possible.
Do not change existing behaviour. test_closures.py has examples.""",
        solution=[("@pkg@/network.py", "from .clock import unroll\n", "from .clock import minutes, unroll\n"),
                  ("@pkg@/network.py", "        self.hops = []\n", '''        self.hops = []
        self._closures = []

    def close(self, station, start, end):
        """Close a station from `start` up to but not including `end`."""
        first, last = minutes(start), minutes(end)
        if last <= first:
            raise ValueError("a closure must end after it starts")
        self._closures.append((station, first, last))

    def is_closed(self, station, minute):
        return any(name == station and first <= minute < last for name, first, last in self._closures)
'''),
                  ("@pkg@/search.py", '''            if ready > hop.depart:
''', '''            if ready > hop.depart or network.is_closed(hop.origin, hop.depart):
'''),
                  ("@pkg@/search.py", '''        if hop.target not in reached or''', '''        if network.is_closed(hop.target, hop.arrive):
            continue
        if hop.target not in reached or''')],
        careless=[("@pkg@/search.py", '''        if hop.trip not in aboard:
''', '''        if network.is_closed(hop.origin, hop.depart) or network.is_closed(hop.target, hop.arrive):
            continue
        if hop.trip not in aboard:
''')],
        test=("test_closures.py", r'''import unittest

from @pkg@.network import Network
from @pkg@.search import earliest


class Closures(unittest.TestCase):
    def test_no_exit_while_closed(self):
        net = Network()
        net.add_trip("R1", [("Aar", "08:00"), ("Bex", "08:30")])
        net.add_trip("R2", [("Aar", "09:00"), ("Bex", "09:30")])
        net.close("Bex", "08:00", "09:00")
        self.assertTrue(net.is_closed("Bex", 480))
        self.assertFalse(net.is_closed("Bex", 540))
        self.assertEqual(earliest(net, "Aar", "Bex", 0), (570, ["R2"]))
'''),
        hidden=r'''

class Closures(unittest.TestCase):
    net = Project.net

    def test_ride_through(self):
        net = self.net(T="A@09:00 B@09:30/09:35 D@10:00", S="B@10:10 E@10:30")
        net.close("B", "09:00", "10:00")
        self.assertEqual(earliest(net, "A", "D", 0), (600, ["T"]))
        self.assertIsNone(earliest(net, "A", "B", 0))
        self.assertIsNone(earliest(net, "A", "E", 0))

    def test_no_boarding(self):
        net = self.net(T="A@09:00 B@09:30", U="A@10:00 B@10:40")
        net.close("A", "08:30", "09:30")
        self.assertEqual(earliest(net, "A", "B", 0), (640, ["U"]))

    def test_wait_inside(self):
        net = self.net(T="A@09:00 B@09:30", U="B@11:00 D@11:30")
        net.close("B", "09:31", "11:00")
        self.assertEqual(earliest(net, "A", "D", 0), (690, ["T", "U"]))

    def test_edges_and_several(self):
        net = self.net(T="A@09:00 B@09:30")
        net.close("B", "09:00", "09:30")
        self.assertEqual(earliest(net, "A", "B", 0), (570, ["T"]))
        net.close("B", "09:30", "09:31")
        self.assertIsNone(earliest(net, "A", "B", 0))
        self.assertEqual([net.is_closed("B", m) for m in (539, 540, 569, 570, 571)], [False, True, True, True, False])
        self.assertFalse(net.is_closed("A", 550))

    def test_first_day_only(self):
        net = self.net(T="A@23:00 B@00:30")
        net.close("B", "00:00", "01:00")
        self.assertEqual(earliest(net, "A", "B", 0), (1470, ["T"]))

    def test_start_in_a_closed_station(self):
        net = self.net(T="A@09:00 B@09:30")
        net.close("A", "08:00", "08:30")
        self.assertEqual(earliest(net, "A", "B", 490), (570, ["T"]))
        self.assertEqual(earliest(net, "A", "A", 490), (490, []))

    def test_bad_closures(self):
        net = Network()
        for start, end in (("10:00", "10:00"), ("10:00", "09:00"), ("10:00", "25:00")):
            with self.assertRaises(ValueError):
                net.close("A", start, end)
'''))

project(
    name="layers", level=2,
    values=lambda rng: dict(pkg=rng.choice(["layers", "settle", "knobs"]), port=rng.randrange(3000, 9000),
                            host=rng.choice(["alpha", "delta", "omega"])),
    files={
        "@pkg@/__init__.py": '"""Settings from several layers of small text files."""\n',
        "@pkg@/errors.py": r'''"""The one exception of the package."""


class ConfigError(Exception):
    """Something in the settings is wrong. The message names the place."""
''',
        "@pkg@/reader.py": r'''"""Read one settings text into {section: {key: value}}. All values are texts.

    # a comment
    colour = green          before any section, so it belongs to "main"
    [server]
    port = 80

A key that appears twice in a section keeps the last value.
"""
import re

from .errors import ConfigError

NAME = re.compile(r"[a-z][a-z0-9_]*")


def parse(text):
    config, section = {}, "main"
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if not NAME.fullmatch(section):
                raise ConfigError(f"line {number}: bad section name {section!r}")
            config.setdefault(section, {})
            continue
        key, equals, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not equals or not NAME.fullmatch(key):
            raise ConfigError(f"line {number}: expected key = value")
        config.setdefault(section, {})[key] = value
    return config
''',
        "@pkg@/merge.py": r'''"""Put layers on top of each other."""


def merge(*layers):
    """One new config. Keys of later layers win. The layers themselves are never changed."""
    out = {}
    for layer in layers:
        for section, values in layer.items():
            target = out.setdefault(section, {})
            for key, value in values.items():
                target[key] = value
    return out
''',
        "@pkg@/resolve.py": r'''"""Replace references: ${key} in the same section, ${section.key} in another one, $$ for one $."""
import re

from .errors import ConfigError

REFERENCE = re.compile(r"\$(?:\$|\{([^}]*)\})")


def resolve(config):
    """A new config without references. Referenced values can hold references themselves.

    A missing target or a circle of references raises ConfigError.
    """
    def value(section, key, trail):
        if key not in config.get(section, {}):
            raise ConfigError(f"unknown reference {section}.{key}")
        if (section, key) in trail:
            raise ConfigError(f"circular reference {section}.{key}")
        trail = trail | {(section, key)}

        def swap(match):
            if match[1] is None:
                return "$"
            left, dot, right = match[1].partition(".")
            return value(left, right, trail) if dot else value(section, left, trail)
        return REFERENCE.sub(swap, config[section][key])

    return {section: {key: value(section, key, frozenset()) for key in values} for section, values in config.items()}
''',
        "@pkg@/typed.py": r'''"""Typed access to a finished config."""
from .errors import ConfigError

WORDS = {"yes": True, "true": True, "on": True, "no": False, "false": False, "off": False}


class Settings:
    def __init__(self, config):
        self._config = config

    def text(self, section, key):
        try:
            return self._config[section][key]
        except KeyError:
            raise ConfigError(f"missing {section}.{key}") from None

    def number(self, section, key):
        try:
            return int(self.text(section, key))
        except ValueError:
            raise ConfigError(f"{section}.{key} is not a whole number") from None

    def flag(self, section, key):
        word = self.text(section, key).lower()
        if word not in WORDS:
            raise ConfigError(f"{section}.{key} is not yes or no")
        return WORDS[word]

    def items(self, section, key):
        """A comma-separated list without empty entries."""
        return [item.strip() for item in self.text(section, key).split(",") if item.strip()]
''',
        "@pkg@/load.py": r'''"""The usual way in: texts from the lowest to the highest layer."""
from .merge import merge
from .reader import parse
from .resolve import resolve
from .typed import Settings


def load(*texts):
    return Settings(resolve(merge(*(parse(text) for text in texts))))
''',
        "test_basic.py": r'''import unittest

from @pkg@.errors import ConfigError
from @pkg@.load import load


class Basic(unittest.TestCase):
    def test_layers(self):
        settings = load("[server]\nport = 80\nhost = @host@", "[server]\nport = @port@")
        self.assertEqual(settings.number("server", "port"), @port@)
        self.assertEqual(settings.text("server", "host"), "@host@")

    def test_references(self):
        settings = load("name = @host@\n[web]\nurl = http://${main.name}:${port}\nport = 81")
        self.assertEqual(settings.text("web", "url"), "http://@host@:81")
        with self.assertRaises(ConfigError):
            load("a = ${b}\nb = ${a}")

    def test_types(self):
        settings = load("on = Yes\nlist = a, b,, c")
        self.assertIs(settings.flag("main", "on"), True)
        self.assertEqual(settings.items("main", "list"), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
'''},
    hidden=r'''import copy
import unittest

from @pkg@.errors import ConfigError
from @pkg@.load import load
from @pkg@.merge import merge
from @pkg@.reader import parse
from @pkg@.resolve import resolve


class Project(unittest.TestCase):
    def test_merge_changes_no_layer(self):
        layers = [{"a": {"x": "1"}}, {"a": {"y": "2"}, "b": {"x": "3"}}, {"b": {"x": "4", "z": "5"}, "c": {}}]
        before = copy.deepcopy(layers)
        merged = merge(*layers)
        self.assertEqual(merged, {"a": {"x": "1", "y": "2"}, "b": {"x": "4", "z": "5"}, "c": {}})
        self.assertEqual(layers, before)
        for section in merged.values():
            section["new"] = "9"
        self.assertEqual(layers, before)
        self.assertEqual(merge(), {})

    def test_shared_references(self):
        config = {"main": {"a": "${b}${b}", "b": "${c}-${c}", "c": "x", "d": "${a}${c}"}}
        self.assertEqual(resolve(config)["main"], {"a": "x-xx-x", "b": "x-x", "c": "x", "d": "x-xx-xx"})
        self.assertEqual(config["main"]["a"], "${b}${b}")

    def test_circles(self):
        for text in ("a = ${a}", "a = ${b}\nb = ${c}\nc = ${a}", "a = x${b}\nb = ${main.b}", "[p]\na = ${q.a}\n[q]\na = ${p.a}"):
            with self.assertRaises(ConfigError, msg=text):
                load(text)

    def test_missing(self):
        for text in ("a = ${b}", "a = ${no.b}", "a = ${}", "b = 1\n[p]\na = ${b}"):
            with self.assertRaises(ConfigError, msg=text):
                load(text)

    def test_dollars(self):
        settings = load("a = $$5\nb = ${a}\nc = $${a}\nd = $")
        self.assertEqual([settings.text("main", k) for k in "abcd"], ["$5", "$5", "${a}", "$"])

    def test_reader(self):
        self.assertEqual(parse("a = 1\n\n#x\n[s]\n[t]\nb = c = d\nb=e\ne ="), {"main": {"a": "1"}, "s": {}, "t": {"b": "e", "e": ""}})
        for text in ("a", "A = 1", "= 1", "[S]", "[]", "a b = 1"):
            with self.assertRaises(ConfigError, msg=text):
                parse(text)

    def test_types(self):
        settings = load("n = x\nf = maybe\ng = OFF")
        self.assertIs(settings.flag("main", "g"), False)
        for call in (lambda: settings.number("main", "n"), lambda: settings.flag("main", "f"), lambda: settings.text("main", "zz"),
                     lambda: settings.text("zz", "n")):
            with self.assertRaises(ConfigError):
                call()
''',
    defects=[
        dict(name="aliasing", about="merging changes a layer, a repair must cover sections that only later layers have",
             broken=[("@pkg@/merge.py", '''            target = out.setdefault(section, {})
            for key, value in values.items():
                target[key] = value
''', '''            if section in out:
                out[section].update(values)
            else:
                out[section] = values
''')],
             careless=[("@pkg@/merge.py", '''    out = {}
    for layer in layers:
''', '''    if not layers:
        return {}
    out = {section: dict(values) for section, values in layers[0].items()}
    for layer in layers[1:]:
'''),
                       ("@pkg@/merge.py", '''            target = out.setdefault(section, {})
            for key, value in values.items():
                target[key] = value
''', '''            if section in out:
                out[section].update(values)
            else:
                out[section] = values
''')],
             test=("test_reuse.py", r'''import unittest

from @pkg@.merge import merge


class Reuse(unittest.TestCase):
    def test_defaults_can_be_used_again(self):
        defaults = {"server": {"port": "80"}}
        self.assertEqual(merge(defaults, {"server": {"port": "@port@"}}), {"server": {"port": "@port@"}})
        self.assertEqual(merge(defaults, {}), {"server": {"port": "80"}})
''')),
        dict(name="twice", about="a false alarm for circles, a repair must keep the detection of real ones",
             broken=[("@pkg@/resolve.py", "        trail = trail | {(section, key)}\n", "        trail.add((section, key))\n"),
                     ("@pkg@/resolve.py", "value(section, key, frozenset())", "value(section, key, set())")],
             careless=[("@pkg@/resolve.py", "trail = trail | {(section, key)}", "trail = trail or frozenset({(section, key)})")],
             test=("test_twice.py", r'''import unittest

from @pkg@.load import load


class Twice(unittest.TestCase):
    def test_same_reference_twice(self):
        settings = load("word = @host@\npair = ${word}-${word}")
        self.assertEqual(settings.text("main", "pair"), "@host@-@host@")
'''))],
    feature=dict(
        name="append", about="a += operator that starts in reader.py and must survive into merge.py",
        prompt="""Add `key += value` to the settings files of the package @pkg@. It appends to a comma-separated list instead of replacing it.
- The new value is the earlier value, then ", ", then the appended value. If the earlier value is empty or there is no earlier value, it is just the appended value.
- The earlier value comes from the same file if the key appeared before in the same section, otherwise from the merged lower layers. A plain `key = value` replaces everything before it, also in its own file.
- Several layers can append to the same key one after the other.
- parse() may return any str subclass for such a value, but its text must be the text of this file alone. merge() still must not change its layers, and its result can be a layer again: merge(a, merge(b, c)) equals merge(a, b, c).
The changes belong in @pkg@/reader.py and @pkg@/merge.py. Do not change existing behaviour. test_append.py has examples.""",
        solution=[("@pkg@/reader.py", '''NAME = re.compile(''', '''

class Append(str):
    """A value that is added to the value of the lower layers."""


def joined(before, after):
    return f"{before}, {after}" if before else str(after)


NAME = re.compile('''),
                  ("@pkg@/reader.py", '''        key, value = key.strip(), value.strip()
''', '''        append = bool(equals) and key.endswith("+")
        key, value = key.removesuffix("+").strip() if append else key.strip(), value.strip()
'''),
                  ("@pkg@/reader.py", '''        config.setdefault(section, {})[key] = value
''', '''        values = config.setdefault(section, {})
        if append:
            before = values.get(key, Append())
            value = type(before)(joined(before, value))
        values[key] = value
'''),
                  ("@pkg@/merge.py", '''"""Put layers on top of each other."""
''', '''"""Put layers on top of each other."""
from .reader import Append, joined
'''),
                  ("@pkg@/merge.py", '''                target[key] = value
''', '''                if isinstance(value, Append) and key in target:
                    value = type(target[key])(joined(target[key], value))
                target[key] = value
''')],
        careless=[("@pkg@/reader.py", '''            before = values.get(key, Append())
            value = type(before)(joined(before, value))
''', '''            value = Append(value)
''')],
        test=("test_append.py", r'''import unittest

from @pkg@.load import load


class AppendTests(unittest.TestCase):
    def test_append_to_lower_layer(self):
        settings = load("[web]\nhosts = a, b", "[web]\nhosts += c")
        self.assertEqual(settings.items("web", "hosts"), ["a", "b", "c"])
        self.assertEqual(settings.text("web", "hosts"), "a, b, c")

    def test_nothing_to_append_to(self):
        self.assertEqual(load("", "hosts += c").text("main", "hosts"), "c")
'''),
        hidden=r'''

class AppendTests(unittest.TestCase):
    def value(self, *texts):
        return load(*texts).text("main", "k")

    def test_same_file(self):
        self.assertEqual(self.value("k = a\nk += b\nk += c"), "a, b, c")
        self.assertEqual(self.value("k += a\nk += b"), "a, b")
        self.assertEqual(self.value("k = z", "k += a\nk += b"), "z, a, b")

    def test_plain_value_replaces(self):
        self.assertEqual(self.value("k = z", "k += a\nk = b"), "b")
        self.assertEqual(self.value("k = z", "k = a\nk += b"), "a, b")
        self.assertEqual(self.value("k = z", "k += a", "k = q", "k += r"), "q, r")

    def test_many_layers(self):
        self.assertEqual(self.value("k = a", "k += b", "k += c"), "a, b, c")
        self.assertEqual(self.value("k += a", "", "k += b", "k += c"), "a, b, c")

    def test_empty(self):
        self.assertEqual(self.value("k =", "k += a"), "a")
        self.assertEqual(self.value("k =\nk += a"), "a")

    def test_layers_stay_unchanged(self):
        layers = [parse("k = a"), parse("k += b"), parse("k += c")]
        first = merge(*layers)
        self.assertEqual(layers, [{"main": {"k": "a"}}, {"main": {"k": "b"}}, {"main": {"k": "c"}}])
        self.assertEqual(merge(*layers), first)
        self.assertEqual(merge(merge(layers[1], layers[2]), {}), {"main": {"k": "b, c"}})

    def test_merge_in_two_steps(self):
        a, b, c = parse("k = a"), parse("k += b"), parse("k += c")
        self.assertEqual(merge(a, merge(b, c)), {"main": {"k": "a, b, c"}})

    def test_syntax(self):
        self.assertEqual(self.value("k+=a\nk  +=  b"), "a, b")
        self.assertEqual(self.value("k = a += b"), "a += b")
        for text in ("+= a", "k +", "K += a"):
            with self.assertRaises(ConfigError, msg=text):
                parse(text)
'''))

project(
    name="roombook", level=3,
    values=lambda rng: dict(pkg=rng.choice(["roombook", "hallplan", "studio"]), room=rng.choice(["Attic", "Cellar", "Loft"])),
    files={
        "@pkg@/__init__.py": '"""Room bookings with repeating dates."""\n',
        "@pkg@/slots.py": r'''"""Times within one day, as minutes after midnight. A slot [begin, end) does not include its end."""
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Slot:
    begin: int
    end: int

    def __post_init__(self):
        if not 0 <= self.begin < self.end <= 24 * 60:
            raise ValueError(f"bad slot {self.begin}-{self.end}")

    def overlaps(self, other):
        """Whether the two slots share at least one minute. Slots that only touch do not overlap."""
        return self.begin < other.end and other.begin < self.end

    def __str__(self):
        return "-".join(f"{m // 60:02}:{m % 60:02}" for m in (self.begin, self.end))


def slot(text):
    """ "09:00-10:30" gives Slot(540, 630)."""
    begin, dash, end = text.partition("-")
    try:
        values = [int(part[:2]) * 60 + int(part[3:]) for part in (begin, end) if part[2] == ":" and len(part) == 5]
        return Slot(*values)
    except (IndexError, TypeError, ValueError):
        raise ValueError(f"bad slot {text!r}") from None
''',
        "@pkg@/repeat.py": r'''"""Repeating dates."""
import calendar
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Repeat:
    """`count` dates that begin with `start`. unit is "day", "week" or "month", every `step` units.

    Monthly dates keep the day of the month of `start`. In months that are too short, the last day
    of that month is used: 31 January, 28 February, 31 March.
    """
    start: date
    unit: str = "week"
    step: int = 1
    count: int = 1

    def __post_init__(self):
        if self.unit not in ("day", "week", "month") or self.step < 1 or self.count < 1:
            raise ValueError("bad repeat")

    def dates(self):
        return [self._date(i * self.step) for i in range(self.count)]

    def _date(self, units):
        if self.unit != "month":
            return self.start + timedelta(days=units * (7 if self.unit == "week" else 1))
        years, month = divmod(self.start.month - 1 + units, 12)
        year = self.start.year + years
        last = calendar.monthrange(year, month + 1)[1]
        return date(year, month + 1, min(self.start.day, last))
''',
        "@pkg@/diary.py": r'''"""All bookings of all rooms."""
from dataclasses import dataclass
from datetime import date

from .slots import Slot


class Clash(Exception):
    """The room is taken. `dates` lists the days with a conflict."""

    def __init__(self, dates):
        super().__init__("taken on " + ", ".join(map(str, dates)))
        self.dates = dates


@dataclass(frozen=True)
class Booking:
    name: str
    room: str
    day: date
    slot: Slot


class Diary:
    def __init__(self):
        self._bookings = []

    def book(self, name, room, slot, repeat):
        """Book a room on every date of `repeat`. With Clash, nothing is booked. Returns the bookings."""
        new = [Booking(name, room, day, slot) for day in repeat.dates()]
        taken = [b.day for b in new if any(old.slot.overlaps(b.slot) for old in self.on(b.day, room))]
        if taken:
            raise Clash(taken)
        self._bookings += new
        return new

    def on(self, day, room=None):
        """The bookings of one day in order of time, then room."""
        found = [b for b in self._bookings if b.day == day and room in (None, b.room)]
        return sorted(found, key=lambda b: (b.slot, b.room))
''',
        "@pkg@/agenda.py": r'''"""Text for one or more days."""


def agenda(diary, days):
    """Each day with its bookings. Days without bookings are left out."""
    lines = []
    for day in days:
        bookings = diary.on(day)
        if bookings:
            lines.append(f"{day:%Y-%m-%d}")
            lines += [f"  {b.slot} {b.room}: {b.name}" for b in bookings]
    return "\n".join(lines)
''',
        "test_basic.py": r'''import unittest
from datetime import date

from @pkg@.agenda import agenda
from @pkg@.diary import Clash, Diary
from @pkg@.repeat import Repeat
from @pkg@.slots import slot


class Basic(unittest.TestCase):
    def test_slot(self):
        self.assertEqual(str(slot("09:00-10:30")), "09:00-10:30")
        with self.assertRaises(ValueError):
            slot("10:00-09:00")

    def test_weekly(self):
        days = Repeat(date(2031, 3, 3), count=3).dates()
        self.assertEqual([d.day for d in days], [3, 10, 17])

    def test_clash(self):
        diary = Diary()
        diary.book("choir", "@room@", slot("09:00-11:00"), Repeat(date(2031, 3, 3), count=2))
        with self.assertRaises(Clash) as caught:
            diary.book("yoga", "@room@", slot("10:00-12:00"), Repeat(date(2031, 3, 10)))
        self.assertEqual(caught.exception.dates, [date(2031, 3, 10)])
        diary.book("yoga", "@room@", slot("11:00-12:00"), Repeat(date(2031, 3, 10)))
        self.assertEqual(agenda(diary, [date(2031, 3, 10)]),
                         "2031-03-10\n  09:00-11:00 @room@: choir\n  11:00-12:00 @room@: yoga")


if __name__ == "__main__":
    unittest.main()
'''},
    hidden=r'''import unittest
from datetime import date, timedelta

from @pkg@.agenda import agenda
from @pkg@.diary import Clash, Diary
from @pkg@.repeat import Repeat
from @pkg@.slots import Slot, slot

D = date(2031, 5, 5)


class Project(unittest.TestCase):
    def test_overlap_everywhere(self):
        edges = (0, 1, 2, 3, 4)
        slots = [Slot(a, b) for a in edges for b in edges if a < b]
        for x in slots:
            for y in slots:
                shared = set(range(x.begin, x.end)) & set(range(y.begin, y.end))
                self.assertIs(bool(x.overlaps(y)), bool(shared), (x, y))

    def test_booking_conflicts(self):
        for text, free in (("09:00-10:00", True), ("12:00-13:00", True), ("09:00-10:01", False), ("11:59-13:00", False),
                           ("10:30-11:00", False), ("09:00-13:00", False), ("10:00-12:00", False)):
            diary = Diary()
            diary.book("a", "@room@", slot("10:00-12:00"), Repeat(D))
            try:
                diary.book("b", "@room@", slot(text), Repeat(D))
                self.assertTrue(free, text)
            except Clash as clash:
                self.assertFalse(free, text)
                self.assertEqual(clash.dates, [D])

    def test_all_or_nothing(self):
        diary = Diary()
        diary.book("a", "@room@", slot("10:00-12:00"), Repeat(D + timedelta(7)))
        with self.assertRaises(Clash):
            diary.book("b", "@room@", slot("11:00-13:00"), Repeat(D, count=3))
        self.assertEqual(diary.on(D), [])
        self.assertEqual(len(diary.book("b", "Other", slot("11:00-13:00"), Repeat(D, count=3))), 3)

    def test_monthly(self):
        def days(start, count, step=1):
            return [(d.year, d.month, d.day) for d in Repeat(start, "month", step, count).dates()]
        self.assertEqual(days(date(2031, 1, 31), 5), [(2031, 1, 31), (2031, 2, 28), (2031, 3, 31), (2031, 4, 30), (2031, 5, 31)])
        self.assertEqual(days(date(2031, 1, 30), 4), [(2031, 1, 30), (2031, 2, 28), (2031, 3, 30), (2031, 4, 30)])
        self.assertEqual(days(date(2031, 2, 28), 3), [(2031, 2, 28), (2031, 3, 28), (2031, 4, 28)])
        self.assertEqual(days(date(2031, 11, 30), 4, 3), [(2031, 11, 30), (2032, 2, 29), (2032, 5, 30), (2032, 8, 30)])
        self.assertEqual(days(date(2031, 12, 15), 2), [(2031, 12, 15), (2032, 1, 15)])
        self.assertEqual(days(date(2032, 2, 29), 2, 12), [(2032, 2, 29), (2033, 2, 28)])

    def test_days_and_weeks(self):
        self.assertEqual(Repeat(D, "day", 3, 3).dates(), [D, D + timedelta(3), D + timedelta(6)])
        self.assertEqual(Repeat(D, "week", 2, 2).dates(), [D, D + timedelta(14)])
        for bad in (dict(unit="year"), dict(step=0), dict(count=0)):
            with self.assertRaises(ValueError):
                Repeat(D, **bad)

    def test_agenda(self):
        diary = Diary()
        diary.book("b", "Z", slot("08:00-09:00"), Repeat(D))
        diary.book("a", "Y", slot("08:00-09:00"), Repeat(D))
        self.assertEqual(agenda(diary, [D - timedelta(1), D]), "2031-05-05\n  08:00-09:00 Y: a\n  08:00-09:00 Z: b")

    def test_bad_slots(self):
        for text in ("", "09:00", "9:00-10:00", "09:00-09:00", "09:00-25:00", "aa:00-10:00"):
            with self.assertRaises(ValueError, msg=text):
                slot(text)
''',
    defects=[
        dict(name="contained", about="one overlap case is missed, a partial repair leaves another one",
             broken=[("@pkg@/slots.py", "return self.begin < other.end and other.begin < self.end",
                      "return self.begin <= other.begin < self.end")],
             careless=[("@pkg@/slots.py", "return self.begin < other.end and other.begin < self.end",
                        "return self.begin <= other.begin < self.end or other.begin <= self.begin and self.end <= other.end")],
             test=("test_around.py", r'''import unittest
from datetime import date

from @pkg@.diary import Clash, Diary
from @pkg@.repeat import Repeat
from @pkg@.slots import slot


class Around(unittest.TestCase):
    def test_long_booking_around_a_short_one(self):
        diary = Diary()
        diary.book("piano", "@room@", slot("14:00-15:00"), Repeat(date(2031, 6, 2)))
        with self.assertRaises(Clash):
            diary.book("party", "@room@", slot("12:00-18:00"), Repeat(date(2031, 6, 2)))
''')),
        dict(name="monthend", about="monthly dates drift after a short month, a repair must not turn into always the last day",
             broken=[("@pkg@/repeat.py", "        return [self._date(i * self.step) for i in range(self.count)]\n", '''        days = [self.start]
        while len(days) < self.count:
            days.append(self._after(days[-1]))
        return days
'''),
                     ("@pkg@/repeat.py", "    def _date(self, units):\n", "    def _after(self, day):\n        units = self.step\n"),
                     ("@pkg@/repeat.py", "            return self.start + timedelta(", "            return day + timedelta("),
                     ("@pkg@/repeat.py", "divmod(self.start.month - 1 + units, 12)", "divmod(day.month - 1 + units, 12)"),
                     ("@pkg@/repeat.py", "year = self.start.year + years", "year = day.year + years"),
                     ("@pkg@/repeat.py", "min(self.start.day, last)", "min(day.day, last)")],
             careless=[("@pkg@/repeat.py", "        return [self._date(i * self.step) for i in range(self.count)]\n", '''        days = [self.start]
        while len(days) < self.count:
            days.append(self._after(days[-1]))
        return days
'''),
                       ("@pkg@/repeat.py", "    def _date(self, units):\n", "    def _after(self, day):\n        units = self.step\n"),
                       ("@pkg@/repeat.py", "            return self.start + timedelta(", "            return day + timedelta("),
                       ("@pkg@/repeat.py", "divmod(self.start.month - 1 + units, 12)", "divmod(day.month - 1 + units, 12)"),
                       ("@pkg@/repeat.py", "year = self.start.year + years", "year = day.year + years"),
                       ("@pkg@/repeat.py", "min(self.start.day, last)",
                        "last if day.day == calendar.monthrange(day.year, day.month)[1] else min(day.day, last)")],
             test=("test_monthly.py", r'''import unittest
from datetime import date

from @pkg@.repeat import Repeat


class Monthly(unittest.TestCase):
    def test_last_of_january(self):
        days = Repeat(date(2031, 1, 31), "month", count=3).dates()
        self.assertEqual(days, [date(2031, 1, 31), date(2031, 2, 28), date(2031, 3, 31)])
'''))],
    feature=dict(
        name="cancel", about="skipped dates in repeat.py and cancellation in diary.py, with counting rules",
        prompt="""Add exceptions to the bookings of the package @pkg@.
1. In @pkg@/repeat.py give Repeat a last attribute `skip`, a tuple of dates, default (). These dates are left out of dates(). `count` still counts them: a weekly repeat with count=4 and one skipped date gives 3 dates. Skipped dates that the repeat never reaches do nothing. If no date is left, dates() returns [].
2. In @pkg@/diary.py add Diary.cancel(name, day, room=None). It removes the bookings with that name on that day, only in `room` if it is given, and returns them in the order of Diary.on. The time is free again. If there is no such booking, raise KeyError.
Do not change existing behaviour. test_cancel.py has examples.""",
        solution=[("@pkg@/repeat.py", "    count: int = 1\n", "    count: int = 1\n    skip: tuple = ()\n"),
                  ("@pkg@/repeat.py", "        return [self._date(i * self.step) for i in range(self.count)]\n",
                   "        days = [self._date(i * self.step) for i in range(self.count)]\n        return [day for day in days if day not in self.skip]\n"),
                  ("@pkg@/diary.py", '''        self._bookings += new
        return new
''', '''        self._bookings += new
        return new

    def cancel(self, name, day, room=None):
        """Remove the bookings of `name` on one day. Returns them. KeyError if there are none."""
        gone = [b for b in self.on(day, room) if b.name == name]
        if not gone:
            raise KeyError(f"{name} has no booking on {day}")
        self._bookings = [b for b in self._bookings if b not in gone]
        return gone
''')],
        careless=[("@pkg@/repeat.py", "        days = [self._date(i * self.step) for i in range(self.count)]\n        return [day for day in days if day not in self.skip]\n", '''        days, i = [], 0
        while len(days) < self.count:
            if self._date(i * self.step) not in self.skip:
                days.append(self._date(i * self.step))
            i += 1
        return days
''')],
        test=("test_cancel.py", r'''import unittest
from datetime import date

from @pkg@.diary import Diary
from @pkg@.repeat import Repeat
from @pkg@.slots import slot


class Cancel(unittest.TestCase):
    def test_skip(self):
        repeat = Repeat(date(2031, 3, 3), count=4, skip=(date(2031, 3, 10),))
        self.assertEqual([d.day for d in repeat.dates()][:3], [3, 17, 24])

    def test_cancel(self):
        diary = Diary()
        diary.book("choir", "@room@", slot("09:00-11:00"), Repeat(date(2031, 3, 3), count=2))
        self.assertEqual(len(diary.cancel("choir", date(2031, 3, 10))), 1)
        diary.book("yoga", "@room@", slot("10:00-12:00"), Repeat(date(2031, 3, 10)))
        with self.assertRaises(KeyError):
            diary.cancel("choir", date(2031, 3, 10))
'''),
        hidden=r'''

class Cancel(unittest.TestCase):
    def test_skip_counts(self):
        week = timedelta(7)
        self.assertEqual(Repeat(D, count=4, skip=(D + week,)).dates(), [D, D + 2 * week, D + 3 * week])
        self.assertEqual(Repeat(D, count=2, skip=(D + timedelta(1), D + 9 * week)).dates(), [D, D + week])
        self.assertEqual(Repeat(D, count=2, skip=(D, D + week)).dates(), [])
        self.assertEqual(Repeat(date(2031, 1, 31), "month", 1, 3, (date(2031, 2, 28),)).dates(), [date(2031, 1, 31), date(2031, 3, 31)])

    def test_skipped_day_is_free(self):
        diary = Diary()
        diary.book("a", "@room@", slot("10:00-12:00"), Repeat(D))
        self.assertEqual(len(diary.book("b", "@room@", slot("10:00-12:00"), Repeat(D, count=3, skip=(D,)))), 2)

    def test_cancel_by_room(self):
        diary = Diary()
        for room, text in (("Y", "12:00-13:00"), ("X", "09:00-10:00"), ("Z", "09:00-10:00")):
            diary.book("a", room, slot(text), Repeat(D, count=2))
        diary.book("b", "X", slot("10:00-11:00"), Repeat(D))
        self.assertEqual([b.room for b in diary.cancel("a", D, "Y")], ["Y"])
        with self.assertRaises(KeyError):
            diary.cancel("a", D, "Y")
        self.assertEqual([b.room for b in diary.cancel("a", D)], ["X", "Z"])
        self.assertEqual([b.name for b in diary.on(D)], ["b"])
        self.assertEqual(len(diary.on(D + timedelta(7))), 3)

    def test_cancel_two_on_one_day(self):
        diary = Diary()
        for text in ("12:00-13:00", "09:00-10:00"):
            diary.book("a", "X", slot(text), Repeat(D))
        self.assertEqual([str(b.slot) for b in diary.cancel("a", D)], ["09:00-10:00", "12:00-13:00"])
        self.assertEqual(diary.on(D), [])
'''))


# ---- longedit: a few exact changes in a long file ----
# Each builder returns (file name, original text, instructions, expected text, careless text, visible test body).

WORDS = ("amber basil cedar delta ember fjord grove harbor indigo juniper kestrel lumen meadow nectar onyx pewter "
         "quartz russet saffron thistle umber velvet willow zephyr").split()


def swap(lines, changes):
    """Apply {index: new line, None to delete, or a list of lines}."""
    out = []
    for i, line in enumerate(lines):
        new = changes.get(i, line)
        out += new if isinstance(new, list) else [] if new is None else [new]
    return out


def names(rng, count):
    """Distinct two-word names with neighbours that look alike."""
    pairs = [f"{a}_{b}" for a in WORDS for b in WORDS if a != b]
    return rng.sample(pairs, count)


def long_settings(rng):
    keys = ["host", "port", "timeout", "retries", "pool_size", "log_level", "cache_ttl", "region", "owner", "batch",
            "queue", "enabled", "backoff"]
    sections, lines, where = names(rng, 62), [], {}
    for section in sections:
        lines.append(f"[{section}]")
        for key in keys:
            value = rng.choice(["on", "off"]) if key == "enabled" else rng.choice(WORDS) if key in ("host", "region", "owner", "queue") \
                else rng.choice(["info", "warn"]) if key == "log_level" else rng.choice([5, 10, 30, 60, 100])
            where[section, key] = len(lines)
            lines.append(f"{key} = {value}" + ("  " if rng.random() < .05 else ""))
        lines.append("")
    changes, wrong, asks = {}, {}, []
    for n, i in enumerate(sorted(rng.sample(range(5, 60), 6))):
        key, value = rng.choice(["timeout", "retries", "pool_size", "cache_ttl", "batch"]), rng.randrange(101, 999)
        at = where[sections[i], key]
        lines[at] = lines[at].rstrip()      # Whether blanks after a changed value stay would be ambiguous.
        changes[at] = f"{key} = {value}"
        wrong[where[sections[i - (n == 3)], key]] = f"{key} = {value}"
        asks.append(f"In section [{sections[i]}] set {key} to {value}.")
    first = min(changes)
    check = f"self.assertIn({changes[first]!r}, LINES)\n        self.assertEqual(len(LINES), {len(lines)})"
    return "services.ini", lines, asks, swap(lines, changes), swap(lines, wrong), check


def long_rates(rng):
    lines, codes = ['"""Rate table. Generated once, now edited by hand."""', "", "SURCHARGE = 1.25", "", "RATES = ["], []
    numbers = rng.sample(range(1000, 9999), 1190)
    for number in numbers:
        codes.append(f"{rng.choice(['ZN', 'ZM', 'NZ'])}-{number}")
        pad = rng.choice(["", "", "", "  ", "\t"])
        lines.append(f'    ("{codes[-1]}", {rng.randrange(1, 90)}.{rng.randrange(100):02}0, "{rng.choice(WORDS)}"),{pad}')
    lines += ["]", ""]
    changes, asks = {2: "SURCHARGE = 1.375"}, ["Set SURCHARGE to 1.375."]
    for i in sorted(rng.sample(range(20, 1180), 5)):
        rate = f"{rng.randrange(100, 900)}.{rng.randrange(1, 10)}25"
        changes[5 + i] = re.sub(r", [\d.]+, ", f", {rate}, ", lines[5 + i])
        asks.append(f"Set the rate of {codes[i]} to {rate}.")
    want = swap(lines, changes)
    check = f"import rates\n        self.assertEqual((rates.SURCHARGE, len(rates.RATES)), (1.375, {len(numbers)}))"
    return "rates.py", lines, asks, want, [line.rstrip() for line in want], check


def long_handlers(rng):
    handlers, lines, at = names(rng, 118), ['"""Request handlers. Every handler has the same shape."""', ""], []
    for name in handlers:
        at.append(len(lines) + 1)
        lines += ["", f"def handle_{name}(request, send):", f'    """Forward {name.replace("_", " ")} requests."""',
                  f"    timeout = {rng.choice([10, 20, 30])}", "    retries = 3", "    for attempt in range(retries):",
                  f"        reply = send({name.replace('_', '-')!r}, request, timeout)", "        if reply is not None:",
                  "            return reply", "    return None", ""]
    changes, wrong, asks = {}, {}, []
    for n, i in enumerate(sorted(rng.sample(range(4, 114), 5))):
        base, name = at[i], handlers[i]
        if n % 2:
            value = rng.randrange(4, 9)
            new, offset = f"    retries = {value}", 3
            asks.append(f"In handle_{name} set retries to {value}.")
        else:
            value = rng.randrange(31, 99)
            new, offset = f"    timeout = {value}", 2
            asks.append(f"In handle_{name} set timeout to {value}.")
        changes[base + offset] = new
        wrong[(at[i + 1] if n == 4 else base) + offset] = new
    i = min(set(range(2, 116)) - {i for i in range(118) if any(at[i] <= c < at[i] + 10 for c in changes)})
    changes[at[i] + 8] = wrong[at[i] + 8] = '    return "unavailable"'
    asks.append(f'In handle_{handlers[i]} return the text "unavailable" instead of None at the end.')
    check = (f"import handlers\n        self.assertEqual(handlers.handle_{handlers[i]}(1, lambda *a: None), 'unavailable')\n"
             f"        self.assertEqual(len(LINES), {len(lines)})")
    return "handlers.py", lines, asks, swap(lines, changes), swap(lines, wrong), check


def long_manifest(rng):
    services, lines, at = names(rng, 190), ["# Deployed services", "services:"], []
    for name in services:
        at.append(len(lines))
        lines += [f"  - name: {name}", f"    image: registry/{name.split('_')[0]}:{rng.randrange(1, 5)}.{rng.randrange(10)}",
                  f"    port: {rng.choice([8080, 8081, 9000])}", f"    replicas: {rng.randrange(1, 4)}",
                  "    deprecated: true" if rng.random() < .4 else "    deprecated: false", "    env:",
                  f"      MODE: {rng.choice(['fast', 'safe'])}", f"      ZONE: {rng.choice(WORDS)}" + rng.choice(["", "", " "])]
    picks = sorted(rng.sample(range(6, 184), 5))
    a, b, c, d, e = picks
    port, count = rng.randrange(7000, 7999), rng.randrange(5, 12)
    changes = {at[a] + 2: f"    port: {port}", at[b] + 3: f"    replicas: {count}", at[c] + 4: None,
               at[d] + 6: [lines[at[d] + 6], "      DEBUG: yes"], at[e] + 1: f"    image: registry/{services[e].split('_')[1]}:9.9"}
    asks = [f"{services[a]}: change port to {port}.", f"{services[b]}: change replicas to {count}.",
            f"{services[c]}: delete its line with deprecated.",
            f"{services[d]}: add the line DEBUG: yes to env, directly after MODE and with the same indentation.",
            f"{services[e]}: change image to registry/{services[e].split('_')[1]}:9.9."]
    wrong = {k: v for k, v in changes.items() if k != at[d] + 6}
    wrong[at[d] + 7] = [lines[at[d] + 7], "      DEBUG: yes"]
    check = f'self.assertIn("    port: {port}", LINES)\n        self.assertEqual(len(LINES), {len(lines)})'
    return "manifest.yaml", lines, asks, swap(lines, changes), swap(lines, wrong), check


def long_ledger(rng):
    lines, ids = ["id,date,account,cents,note"], rng.sample(range(100000, 999999), 1900)
    for i in ids:
        note = rng.choice(["", '"paid, late"', "refund", " cash", "cash "])
        lines.append(f"{i},2031-{rng.randrange(1, 13):02}-{rng.randrange(1, 29):02},{rng.choice(WORDS)},{rng.randrange(-90000, 90000)},{note}")
    a, b, c, d, e = sorted(rng.sample(range(30, 1870), 5))
    row, cents = f"{rng.randrange(10000, 99999)},2031-07-01,{rng.choice(WORDS)},4200,late entry", rng.randrange(100000, 999999)

    def field(i, column, value):
        parts = lines[1 + i].split(",", 4)
        return ",".join(parts[:column] + [value] + parts[column + 1:])
    changes = {1 + a: field(a, 3, str(cents)), 1 + b: None, 1 + c: [lines[1 + c], row], 1 + d: field(d, 2, "suspense"), 1 + e: None}
    asks = [f"In row {ids[a]} change cents to {cents}.", f"Delete row {ids[b]}.", f"Insert this row directly after row {ids[c]}: {row}",
            f"In row {ids[d]} change account to suspense.", f"Delete row {ids[e]}."]
    wrong = {**changes, 1 + c: [row, lines[1 + c]]}
    check = f"self.assertIn({row!r}, LINES)\n        self.assertEqual(len(LINES), {len(lines) - 1})"
    return "ledger.csv", lines, asks, swap(lines, changes), swap(lines, wrong), check


def long_guide(rng):
    lines, at, chapters = ["# Workshop guide", ""], {}, names(rng, 45)
    for chapter in chapters:
        lines += [f"## {chapter.replace('_', ' ').title()}", ""]
        for step in range(1, 13):
            at[chapter, step] = len(lines)
            lines.append(f"{step}. Move the {rng.choice(WORDS)} tray to the {rng.choice(WORDS)} shelf." + rng.choice(["", "", "  "]))
            if rng.random() < .8:
                lines.append(f"\tCheck the {rng.choice(WORDS)} label first." + rng.choice(["", " "]))
        lines.append("")
    lines.append("End of the guide.")
    changes, asks = {}, []
    for i in sorted(rng.sample(range(2, 44), 6)):
        chapter, step = chapters[i], rng.randrange(2, 12)
        new = f"{step}. Leave the {rng.choice(WORDS)} tray on the {rng.choice(WORDS)} bench."
        lines[at[chapter, step]] = lines[at[chapter, step]].rstrip()
        changes[at[chapter, step]] = new
        asks.append(f'In the chapter "{chapter.replace("_", " ").title()}" replace the line of step {step} with: {new}')
    want = swap(lines, changes)
    check = f"self.assertIn({new!r}, LINES)\n        self.assertEqual(LINES[:2], ['# Workshop guide', ''])"
    return "guide.md", lines, asks, want, want + [""], check


LONGEDIT = [("settings", 1, "same keys in 62 sections, the section must be right", long_settings),
            ("rates", 1, "table rows with number formats and trailing blanks to preserve", long_rates),
            ("handlers", 2, "118 functions of the same shape", long_handlers),
            ("manifest", 2, "change, delete and insert lines in repeated blocks", long_manifest),
            ("ledger", 3, "1,900 rows: edit, delete and insert by id", long_ledger),
            ("guide", 3, "tabs, trailing blanks and no newline at the end", long_guide)]
LONG_VISIBLE = r'''"""A quick look only. It does not check every change."""
import pathlib
import unittest

LINES = pathlib.Path(__file__).with_name("@name@").read_bytes().decode().split("\n")


class Layout(unittest.TestCase):
    def test_layout(self):
        @check@
'''
LONG_HIDDEN = r'''import pathlib
import unittest


class Exact(unittest.TestCase):
    def test_exact(self):
        got = pathlib.Path("/work/@name@").read_bytes().split(b"\n")
        want = pathlib.Path(__file__).with_name("expected.txt").read_bytes().split(b"\n")
        for i, (a, b) in enumerate(zip(got, want), 1):
            self.assertEqual(a, b, f"line {i}")
        self.assertEqual(len(got), len(want), "number of lines")
'''


# ---- Building the bank ----

NO_TESTS = "Do not change the test files."


def make_implement(part, seed):
    values = part["values"](random.Random(f"implement:{part['name']}:{seed}"))
    path = part["name"] + ".py"
    stub, body, visible, hidden = (fill(part[k], values) for k in ("stub", "body", "visible", "hidden"))
    doc = stub[:stub.index('"""', 3) + 4] + "\n"
    bad = edit({path: body}, [(path, fill(a, values), fill(b, values)) for a, b in part["careless"]])[path]
    prompt = (f"Implement {path}. The text at the top of the file is the full specification, and all of it counts. "
              f"test_{path} shows a few examples only. Use the Python standard library only. {NO_TESTS}")
    return Task(f"implement-{part['name']}", "implement", part["level"], part["about"], prompt,
                {path: stub, f"test_{path}": visible}, {"hidden_checks.py": hidden}, {path: doc + body}, {path: doc + bad})


def make_projects(part, seed):
    rng = random.Random(f"project:{part['name']}:{seed}")
    values = part["values"](rng)

    def changes(items):
        return [tuple(fill(text, values) for text in item) for item in items]
    good = {fill(path, values): fill(text, values) for path, text in part["files"].items()}
    hidden = fill(part["hidden"], values)
    # Seeds that follow each other take turns, so the second pass over the bank meets the other defect.
    defect = part["defects"][(seed + PROJECTS.index(part)) % len(part["defects"])]
    broken = edit(good, changes(defect["broken"]))
    name, test = defect["test"][0], fill(defect["test"][1], values)
    fixed = {path: good[path] for path in broken}
    fix = Task(f"fix-{part['name']}-{defect['name']}", "fix", part["level"], defect["about"],
               f"One test in {name} fails. Find the defect in the package {values['pkg']} and fix it, so that the package does "
               f"what its docstrings say in every case, not only in this test. Change as little as possible. {NO_TESTS}",
               {**good, **broken, name: test}, {"hidden_checks.py": hidden}, fixed,
               {**fixed, **edit(good, changes(defect["careless"]))})
    feature = part["feature"]
    solution = edit(good, changes(feature["solution"]))
    extend = Task(f"extend-{part['name']}-{feature['name']}", "extend", min(3, part["level"] + 1), feature["about"],
                  fill(feature["prompt"], values) + " " + NO_TESTS,
                  {**good, feature["test"][0]: fill(feature["test"][1], values)},
                  {"hidden_checks.py": hidden + fill(feature["hidden"], values)}, solution,
                  {**solution, **edit({**good, **solution}, changes(feature["careless"]))})
    return fix, extend


def make_longedit(name, level, about, build, seed):
    path, lines, asks, want, wrong, check = build(random.Random(f"longedit:{name}:{seed}"))
    prompt = (f"Make exactly these changes in {path} and leave every other byte of the file as it is, including blanks at "
              f"the ends of lines:\n" + "\n".join(f"- {ask}" for ask in asks) +
              f"\nThe file has {len(lines)} lines. Rewriting all of it is slow and risky. {NO_TESTS}")
    values = dict(name=path, check=check)
    return Task(f"longedit-{name}", "longedit", level, about, prompt,
                {path: "\n".join(lines), "test_layout.py": fill(LONG_VISIBLE, values)},
                {"hidden_checks.py": fill(LONG_HIDDEN, values), "expected.txt": "\n".join(want)},
                {path: "\n".join(want)}, {path: "\n".join(wrong)})


def bank(seed):
    """All tasks for a seed, always in the same order. Other seeds give other names, numbers and defects."""
    pairs = [make_projects(part, seed) for part in PROJECTS]
    tasks = ([make_implement(part, seed) for part in IMPLEMENT] + [fix for fix, _ in pairs] + [ext for _, ext in pairs] +
             [make_longedit(*part, seed) for part in LONGEDIT])
    for task in tasks:
        # A number at the start of each prompt keeps a server from resuming a conversation about a
        # similar task of another bank. The mark is for the tests: no prompt or workspace may hold it.
        mark = hashlib.sha256(f"{task.id}:{seed}".encode()).hexdigest()[:24]
        task.prompt = f"Task {int(hashlib.sha256(f'number:{mark}'.encode()).hexdigest()[:8], 16)}. {task.prompt}"
        task.hidden["hidden_checks.py"] = f"# hidden-mark {mark}\n" + task.hidden["hidden_checks.py"]
    return tasks


def bank_sha(tasks):
    return hashlib.sha256("".join(task.sha for task in tasks).encode()).hexdigest()


def check_task(task):
    """Prove one task in the sandbox. Returns (problems, note)."""
    bad = []

    def grade(files):
        with tempfile.TemporaryDirectory(prefix="agentload-") as folder:
            write_tree(folder, files)
            return run_visible(folder)[0], grade_files(files, task.hidden)
    seen, unseen = grade(task.files)
    if unseen["ok"]:
        bad.append("the starting state passes the hidden tests")
    if task.kind != "longedit" and seen["ok"]:
        bad.append("the starting state passes the visible tests")
    seen, unseen = grade({**task.files, **task.solution})
    if not unseen["ok"]:
        bad.append(f"the reference fails the hidden tests: {unseen['stopped']} {unseen['output'][-1500:]}")
    if not seen["ok"]:
        bad.append(f"the reference fails the visible tests: {seen['output'][-1500:]}")
    count = unseen["ran"]
    seen, unseen = grade({**task.files, **task.careless})
    if not seen["ok"]:
        bad.append(f"the careless solution fails the visible tests: {seen['output'][-1500:]}")
    if unseen["ok"]:
        bad.append("the careless solution passes the hidden tests")
    return bad, f"{count} hidden tests, careless fails {unseen['bad'] or unseen['stopped']}"


# ---- Agent ----

SYSTEM = """You are a careful software engineer. You work on one small project through tools.
Look at the files first, make the change that is asked for, run the tests, and call finish when you are done.
Paths are relative to the project folder. The project is Python 3 and uses the standard library only.
Some checks are not visible to you, so follow the written requirements in full and not only the visible tests.
Prefer replace_in_file for small changes in existing files. Every reply must contain at least one tool call."""


def function(name, description, required, **props):
    return dict(type="function", function=dict(name=name, description=description, parameters=dict(
        type="object", properties=props, required=required, additionalProperties=False)))


def described(kind, text):
    return dict(kind, description=text)


# The order and the text of these are part of the server's cached prompt prefix. Never vary them within a run.
TOOLS = [
    function("list_files", "List all files of the project with their line counts", []),
    function("read_file", "Read a text file, or only an inclusive range of its lines", ["path"], path=qualify.STR,
             start_line=described(qualify.INT, "First line, counted from 1"), end_line=described(qualify.INT, "Last line")),
    function("write_file", "Create a file or replace its whole content", ["path", "content"], path=qualify.STR, content=qualify.STR),
    function("replace_in_file", "Replace one piece of text in a file. old must occur exactly once", ["path", "old", "new"],
             path=qualify.STR, old=qualify.STR, new=qualify.STR),
    function("run_tests", "Run the visible tests and return their output", []),
    function("finish", "End the task", ["summary"], summary=qualify.STR),
]
STRIKES = 3     # Replies in a row without a usable tool call end a task. Server errors in a row stop an agent


def ran_out(result):
    """Did a test run end at a time limit? At the CPU limit the kernel kills the program, which leaves no other sign."""
    return bool(result["stopped"]) and (result["stopped"] == "wall-clock timeout" or result["seconds"] >= 0.9 * LIMITS["cpu"])


class Stop(Exception):
    """Ends the model loop of a task. The text is the way it ended."""


def classify(call):
    """(verdict, arguments or None, message). The verdict is parsed, unknown tool, bad JSON or schema error."""
    args, reasons = qualify.parse_call(call, TOOLS)
    if not reasons:
        return "parsed", args, ""
    if args is not None:
        return "schema error", None, "; ".join(reasons)
    return "unknown tool" if reasons[0].startswith("unknown tool") else "bad JSON", None, reasons[0]


def seed_for(run_seed, *parts):
    """The sampling seed of a task. Attempts above 0 add themselves to the parts, so attempt 0 keeps its old seeds."""
    return int(hashlib.sha256(json.dumps([run_seed, *parts]).encode()).hexdigest()[:8], 16) % (1 << 31)


def retry_after(value):
    """Seconds from a Retry-After header. Dates and nonsense count as one second."""
    try:
        return min(30.0, max(0.05, float(value)))
    except (TypeError, ValueError):
        return 1.0


def split_time(row):
    """(prefill, decode, waiting) seconds of one finished request.

    With the server's own timings, the rest of the elapsed time is queueing inside the server. Without
    them that queueing cannot be seen: it counts as prefill, which then means time to first content.
    """
    timings, elapsed = row.get("timings") or {}, row["elapsed"]
    if isinstance(timings.get("prompt_ms"), (int, float)) and isinstance(timings.get("predicted_ms"), (int, float)):
        prefill = min(elapsed, timings["prompt_ms"] / 1000)
        decode = min(elapsed - prefill, timings["predicted_ms"] / 1000)
        return prefill, decode, elapsed - prefill - decode
    first = elapsed if row["first_content_ms"] is None else row["first_content_ms"] / 1000
    return first, elapsed - first, 0.0


class Agent(threading.Thread):
    def __init__(self, run, port, number):
        super().__init__(name=f"{port}-{number}")
        self.load, self.port, self.number = run, port, number
        self.sock = None

    def run(self):
        broken = 0
        try:
            while broken < STRIKES and (item := self.load.take(self.port)):
                broken = broken + 1 if self.attempt(*item) == "server-error" else 0
            if broken >= STRIKES:
                self.load.note(f"port {self.port}, agent {self.number}: stopped after {broken} server errors in a row")
        except Exception as error:      # A fault in the harness must end the run, not one quiet thread.
            self.load.fail(f"{type(error).__name__}: {error}")

    # One request

    def post(self, body, deadline):
        """Like bench2.post, with a deadline and with the headers of a refusal. Returns (record, events, retry)."""
        data = json.dumps(body).encode()
        rec = dict(request_sha=bench.digest(data))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.load.args.timeout)

        def limit():
            left = deadline - time.monotonic()
            if left <= 0:
                raise Stop("timeout")
            self.sock.settimeout(min(left, self.load.args.timeout))
        try:
            conn.connect()
            self.sock, start = conn.sock, time.monotonic()
            limit()
            conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
            response = conn.getresponse()
            rec["ttfb_ms"] = 1000 * (time.monotonic() - start)
            if response.status != 200:
                text = response.read(2000).decode("utf-8", "replace")
                if response.status == 503:
                    return rec, None, retry_after(response.getheader("Retry-After"))
                raise RuntimeError(f"HTTP {response.status}: {text}")
            events, pending, now = [], b"", 0.0
            while not response.isclosed():
                limit()
                piece = response.read1(1 << 16)
                now = time.monotonic() - start
                if not piece:
                    break
                *lines, pending = (pending + piece).split(b"\n")
                events += [(now, json.loads(line[5:])) for line in lines if line.startswith(b"data:") and b"[DONE]" not in line]
            if pending.startswith(b"data:") and b"[DONE]" not in pending:
                events.append((now, json.loads(pending[5:])))
            return dict(rec, elapsed=now), events, None
        except TimeoutError:
            if time.monotonic() >= deadline - 0.01:
                raise Stop("timeout") from None
            raise
        finally:
            self.sock = None
            conn.close()

    def ask(self, state, messages):
        """One model reply with its log line. Raises Stop when the task cannot go on."""
        load, args = self.load, self.load.args
        # One seed for every step of a task makes a sampled agent as repeatable as a greedy one: a turn that comes
        # again in the same state draws the same tokens again. --step-seeds gives each step its own seed.
        seed = seed_for(state["seed"], "step", state["steps"]) if getattr(args, "step_seeds", False) else state["seed"]
        body = load.body(messages, seed)
        row = dict(type="request", **dict(state["label"], seed=seed), step=state["steps"], t0=load.now(), rejections=0, backoff_s=0.0,
                   prompt=None, cached=None, completion=None, ttfb_ms=None, first_content_ms=None, elapsed=0.0,
                   timings=None, finish=None, calls=[], error=None)
        began = time.monotonic()
        try:
            while True:
                began = time.monotonic()
                rec, events, wait = self.post(body, state["deadline"])
                if events is not None:
                    break
                row["rejections"] += 1
                if row["rejections"] > args.max_retries:
                    raise RuntimeError(f"HTTP 503 after {args.max_retries} retries")
                pause = min(wait, max(0.0, state["deadline"] - time.monotonic()))
                load.halt.wait(pause)
                row["backoff_s"] += time.monotonic() - began
                if load.halt.is_set() or time.monotonic() >= state["deadline"]:
                    began = time.monotonic()
                    raise Stop("timeout")
            reply = bench2.digest_events(rec, events)
            message = qualify.message_from(events)
            bursts = reply["bursts"]
            row.update(rec, prompt=reply["prompt"], cached=reply["cached"], completion=reply["n"], finish=reply["finish"],
                       timings=reply.get("timings"), first_content_ms=1000 * bursts[0][0] if bursts else None)
        except (Stop, RuntimeError, OSError, http.client.HTTPException, ValueError, LookupError, TypeError, AttributeError) as error:
            row["elapsed"] = time.monotonic() - began
            how = "timeout" if isinstance(error, Stop) else "server-error"
            if any(word in str(error) for word in ("context_length", "exceed_context_size")):    # The second is llama.cpp
                how = "context"
            if load.halt.is_set() or how == "timeout" and state["cutoff"]:
                how = "cutoff"
            row["error"] = str(error) if isinstance(error, Stop) else f"{type(error).__name__}: {error}"[:600]
            raise Stop(how) from error
        else:
            row.update(zip(("prefill_s", "decode_s", "wait_s"), split_time(row)))
            for key in ("prefill_s", "decode_s", "wait_s"):
                state[key] += row[key]
            state["tokens_in"] += row["prompt"] or 0
            state["cached"] += row["cached"] or 0
            state["tokens_out"] += row["completion"]
            verdicts = [(call, *classify(call["function"])) for call in message.get("tool_calls") or []]
            row["calls"] = [dict(name=call["function"]["name"][:80], verdict=verdict) for call, verdict, _, _ in verdicts]
            return row, message, verdicts
        finally:
            state["wait_s"] += row["backoff_s"]
            state["model_s"] += row["elapsed"]
            row["t1"] = load.now()
            load.write(row)

    # One task

    def tool(self, space, state, name, args, masks=()):
        """The result text of one valid call."""
        if name == "finish":
            if time.monotonic() >= state["deadline"]:       # A test run earlier in the same reply used up the budget.
                raise Stop("cutoff" if state["cutoff"] else "timeout")
            state["summary"] = args["summary"][:500]
            raise Stop("finish")
        if name == "run_tests":
            with self.load.slots:
                result, text = run_visible(space.root, masks)
            # --tool-delay stands for a slow build or test suite: the agent waits while its server is free.
            self.load.halt.wait(self.load.args.tool_delay)
            state["test_runs"] += 1
            state["test_timeouts"] = state["test_timeouts"] + 1 if ran_out(result) else 0
            cap = self.load.args.max_test_timeouts
            if cap and state["test_timeouts"] >= cap:
                self.load.write(dict(type="cap", **state["label"], step=state["steps"], test_timeouts=cap, t=self.load.now()))
                print(f"{self.load.now():8.1f}s port {self.port} agent {self.number} {state['label']['task']:32} "
                      f"CAP: {cap} test runs in a row hit the time limit", flush=True)
                raise Stop("test-timeouts")
            return text
        try:
            return getattr(space, name)(**args)
        except ToolError as error:
            return f"error: {error}"

    def talk(self, task, space, state, messages):
        """The model loop. Always ends with Stop."""
        strikes, limit = 0, self.load.args.max_context
        for state["steps"] in range(1, self.load.args.max_steps + 1):
            if self.load.halt.is_set():
                raise Stop("cutoff")
            row, message, verdicts = self.ask(state, messages)
            if limit and (row["prompt"] or 0) > limit:
                raise Stop("context")
            cut = " Your reply was cut off at the output limit, so make smaller edits." if row["finish"] == "length" else ""
            broken = next((text for _, verdict, _, text in verdicts if verdict == "bad JSON"), None)
            strikes = 0 if any(verdict == "parsed" for _, verdict, _, _ in verdicts) and not broken else strikes + 1
            if broken:
                # Servers refuse a history with malformed arguments, so this reply cannot be sent back. None of its calls run.
                messages.append(dict(role="user", content=f"Your last reply was dropped: {broken[:300]}.{cut} Nothing was changed. Try again."))
            elif not verdicts:
                messages += [qualify.echo(message, "received"),
                             dict(role="user", content=f"There was no tool call.{cut} Go on with the tools, or call finish if the task is done.")]
            else:
                results = []
                began = time.monotonic()
                try:
                    for i, (call, verdict, args, text) in enumerate(verdicts):
                        call["id"] = call["id"] or f"call_{state['steps']}_{i}"
                        content = self.tool(space, state, call["function"]["name"], args, task.masks) if verdict == "parsed" else f"error: {text}"
                        results.append(dict(role="tool", tool_call_id=call["id"], content=content))
                finally:
                    state["tools_s"] += time.monotonic() - began
                    messages += [qualify.echo(message, "received"), *results]
            if strikes >= STRIKES:
                raise Stop("tool-format")
        raise Stop("step-limit")

    def attempt(self, order, cycle, task, used=None):
        """Work on one task, grade it, write its line. Returns the failure class or None. `used` is the time of the first try."""
        load, args = self.load, self.load.args
        seed = seed_for(args.seed, task.id, cycle, *(["attempt", args.attempt] if args.attempt else []))
        label = dict(task=task.id, kind=task.kind, level=task.level, order=order, cycle=cycle, port=self.port, agent=self.number,
                     model=args.model, attempt=args.attempt, seed=seed)
        start, limit = time.monotonic(), args.task_timeout
        if args.total_budget is not None:
            limit = max(0.0, min(limit, args.total_budget - used))
        ends = start + limit
        state = dict(label=label, seed=seed, steps=0, deadline=min(ends, load.last), cutoff=load.last < ends,
                     prefill_s=0.0, decode_s=0.0, wait_s=0.0, model_s=0.0, tools_s=0.0, tokens_in=0, tokens_out=0, cached=0,
                     test_runs=0, test_timeouts=0, summary=None)
        row = dict(type="task", **label, **task.tags, sha=task.sha, budget_s=limit, used_s=used, t0=load.now())
        messages = [dict(role="system", content=SYSTEM), dict(role="user", content=task.prompt)]
        with tempfile.TemporaryDirectory(prefix="task-", dir=load.work) as folder:
            space = Workspace(Path(folder) / "project", task.files)
            try:
                self.talk(task, space, state, messages)
            except Stop as stop:
                ended = str(stop)
            worked = time.monotonic() - start
            files, verify = space.snapshot(), time.monotonic()
            graded = None
            if ended in ("finish", "step-limit", "tool-format", "test-timeouts"):
                with load.slots:
                    graded = grade_files(files, task.hidden, task.masks)
        verified = bool(graded and graded["ok"])
        failure = None if verified else "hidden-fail" if ended == "finish" else ended
        row.update(verified=verified, failure=failure, ended=ended,
                   hidden=graded and {k: graded[k] for k in ("ran", "bad", "stopped")},
                   work_s=worked, verify_s=time.monotonic() - verify, wall_s=time.monotonic() - start, t1=load.now(),
                   files_sha=bench.digest(json.dumps(files, sort_keys=True).encode()),
                   **{k: state[k] for k in ("steps", "prefill_s", "decode_s", "wait_s", "model_s", "tools_s", "tokens_in", "tokens_out",
                                            "cached", "test_runs", "test_timeouts", "summary")})
        if task.scan:
            row["flags"] = task.scan(messages)
        load.write(row)
        if args.keep:
            write_tree(args.keep / f"{order:04}-{task.id}", {
                **{f"project/{k}": v for k, v in files.items()}, "messages.json": json.dumps(messages, indent=1),
                "hidden-output.txt": graded["output"] if graded else ""})
        print(f"{load.now():8.1f}s port {self.port} agent {self.number} {task.id:32} "
              f"{'VERIFIED' if verified else failure} steps={state['steps']} out={state['tokens_out']}", flush=True)
        return failure


class Order:
    """The fixed task order. Every block of four holds one task of each kind. Each pass uses a new bank.

    Jobs of a --bank keep the order of their file and are given out once."""

    def __init__(self, seed, kinds=KINDS, only=None, jobs=None):
        self.jobs = jobs
        self.seed, self.kinds, self.items, self.at, self.lock = seed, kinds, [], 0, threading.Lock()
        self.only = None if only is None else self.pick(only)

    def pick(self, only):
        """The chosen tasks as (order, cycle, task, used), with the order numbers they have in the full run."""
        plans, out = {}, []
        for item in sorted(only, key=lambda item: item["order"]):
            cycle = item["cycle"]
            if cycle not in plans:
                plans[cycle] = {task.id: task for task in self.plan(cycle)}
            task = plans[cycle].get(item["task"])
            if task is None or task.sha != item["sha"]:
                raise ValueError(f"--only: task {item['task']} of cycle {cycle} is not the one in this bank")
            out.append((item["order"], cycle, task, item.get("used_s")))
        if len({(cycle, task.id) for _, cycle, task, _ in out}) != len(out):
            raise ValueError("--only: a task is listed twice")
        return out

    def plan(self, cycle):
        if self.jobs is not None:
            return [job for job in self.jobs if job.kind in self.kinds] if cycle == 0 else []
        rng, groups = random.Random(f"order:{self.seed}:{cycle}"), {kind: [] for kind in self.kinds}
        for task in bank(self.seed + cycle):
            if task.kind in groups:
                groups[task.kind].append(task)
        for group in groups.values():
            rng.shuffle(group)
        out = []
        while any(groups.values()):
            block = [group.pop() for group in groups.values() if group]
            rng.shuffle(block)
            out += block
        return out

    def next(self):
        """The next (order, cycle, task), or with a list of chosen tasks (order, cycle, task, used). None at the end of a list or --bank."""
        with self.lock:
            if self.only is not None:
                self.at += 1
                return self.only[self.at - 1] if self.at <= len(self.only) else None
            while self.at >= len(self.items):
                cycle = self.items[-1][0] + 1 if self.items else 0
                more = [(cycle, task) for task in self.plan(cycle)]
                if not more:
                    return None
                self.items += more
            self.at += 1
            return self.at - 1, *self.items[self.at - 1]


class Load:
    """Shared state of one run."""

    def __init__(self, args, out):
        self.args, self.out, self.work = args, out, args.work
        self.lock, self.halt, self.slots = threading.Lock(), threading.Event(), threading.Semaphore(args.sandboxes)
        # With --same-order every port walks the whole order by itself, which makes two servers comparable.
        only = args.chosen["tasks"] if args.only else None
        shared = Order(args.seed, args.kinds, only, args.jobs)
        self.orders = {port: Order(args.seed, args.kinds, only, args.jobs) if args.same_order else shared for port in args.port}
        self.taken, self.notes, self.fault = collections.Counter(), [], None
        self.start, self.last = time.monotonic(), math.inf
        self.window = args.duration
        if args.duration is not None and args.grace is not None:
            self.last = self.start + args.duration + args.grace

    def now(self):
        return time.monotonic() - self.start

    def body(self, messages, seed):
        """The sampling fields of bench.py, which bench2.py sends too. Nothing else is ever set."""
        args = self.args
        body = dict(model=args.model, messages=messages, temperature=args.temperature, max_tokens=args.max_tokens,
                    reasoning_effort=args.effort, stream=True, stream_options={"include_usage": True})
        if args.temperature:
            body.update(seed=seed, top_k=20, top_p=0.95)
        return dict(body, tools=TOOLS)

    def write(self, row):
        with self.lock:
            print(json.dumps(row), file=self.out, flush=True)

    def note(self, text):
        self.notes.append(text)
        print("NOTE", text, file=sys.stderr, flush=True)

    def fail(self, text):
        self.fault = self.fault or text
        self.halt.set()

    def take(self, port):
        if self.halt.is_set() or self.window is not None and self.now() >= self.window:
            return None
        order = self.orders[port]
        with self.lock:
            if self.args.tasks is not None and self.taken[id(order)] >= self.args.tasks:
                return None
            self.taken[id(order)] += 1
        return order.next()

    def go(self):
        agents = [Agent(self, port, n) for n in range(self.args.agents) for port in self.args.port]
        for agent in agents:
            agent.start()
        try:
            while any(agent.is_alive() for agent in agents):
                for agent in agents:
                    agent.join(0.2)
        except KeyboardInterrupt:
            self.note("interrupted")
            self.halt.set()
        if self.halt.is_set():
            for agent in agents:
                sock = agent.sock
                if sock:
                    try:
                        sock.shutdown(2)    # Wakes a thread that waits for data.
                    except OSError:
                        pass
            for agent in agents:
                agent.join()
        self.write(dict(type="end", t=self.now(), notes=self.notes, fault=self.fault))


# ---- Summary ----

def wilson(passed, total, z=1.959964):
    """95% interval for a share."""
    if not total:
        return None
    share, z2 = passed / total, z * z
    middle, half = share + z2 / (2 * total), z * math.sqrt(share * (1 - share) / total + z2 / (4 * total * total))
    return max(0.0, (middle - half) / (1 + z2 / total)), min(1.0, (middle + half) / (1 + z2 / total))


def summarize(rows, port=None):
    """Numbers for one port, or for all. Pure function.

    The window is --duration, or the time of the last task when --tasks ended the run. Rates count only what was done
    inside the window, so the emptier phase in which the last tasks end does not dilute them. The pass
    rate covers every attempt, also those that ended after the window.
    """
    head = next(r for r in rows if r["type"] == "run")
    tasks = [r for r in rows if r["type"] == "task" and port in (None, r["port"])]
    requests = [r for r in rows if r["type"] == "request" and port in (None, r["port"])]
    tried = [r for r in tasks if r["failure"] not in UNCOUNTED]
    last = max((r["t1"] for r in tasks), default=0.0)
    window = min(head["duration"], last) if head["duration"] and head["tasks"] else head["duration"] or last
    passed = [r for r in tried if r["verified"]]
    timely = [r for r in passed if r["t1"] <= window]
    done = [r for r in requests if r["completion"] is not None]

    def inside(r):
        """The share of a reply's tokens that arrived inside the window, spread evenly over its decode time."""
        if r["t1"] <= window:
            return 1.0
        return max(0.0, window - (r["t1"] - r["decode_s"])) / r["decode_s"] if r["decode_s"] else 0.0
    tokens = sum(r["completion"] * inside(r) for r in done)
    wall = sum(r["wall_s"] for r in tasks)
    parts = {k: sum(r[k] for r in tasks) for k in ("prefill_s", "decode_s", "tools_s", "wait_s", "verify_s")}
    firsts = [r["first_content_ms"] for r in done if r["first_content_ms"] is not None]
    calls = collections.Counter(c["verdict"] for r in done for c in r["calls"])
    prompt = sum(r["prompt"] or 0 for r in done)
    return dict(
        window_s=window, verified_in_window=len(timely), verified_per_hour=3600 * len(timely) / window if window else None,
        attempted=len(tried), verified=len(passed), pass_rate=len(passed) / len(tried) if tried else None,
        pass_interval=wilson(len(passed), len(tried)), cut_off=len(tasks) - len(tried), late=len(passed) - len(timely),
        failures={k: n for k in FAILURES if (n := sum(r["failure"] == k for r in tried))},
        kinds={k: [sum(r["verified"] for r in part), len(part)] for k in KINDS + JOB_KINDS if (part := [r for r in tried if r["kind"] == k])},
        completion_tokens=sum(r["completion"] for r in done), completion_per_s=tokens / window if window else None,
        prompt_tokens=prompt, cached_share=sum(r["cached"] or 0 for r in done) / prompt if prompt else None,
        share={k[:-2]: x / wall for k, x in dict(parts, other_s=wall - sum(parts.values())).items()} if wall else {},
        server_timings=bool(done) and all((r["timings"] or {}).get("predicted_ms") is not None for r in done),
        first_content_p50_ms=bench2.percentile(firsts, 50), first_content_p95_ms=bench2.percentile(firsts, 95),
        requests=len(requests), request_errors=sum(bool(r["error"]) for r in requests),
        queue_rejections=sum(r["rejections"] for r in requests),
        tool_calls=sum(calls.values()), tool_verdicts=dict(calls),
        tool_error_rate=1 - calls["parsed"] / sum(calls.values()) if calls else None,
        replies_without_call=sum(not r["calls"] for r in done))


def show(name, s):
    def number(value, form="{:.1f}"):
        return "-" if value is None else form.format(value)
    low, high = s["pass_interval"] or (None, None)
    percent = "{:.1%}"
    return "\n".join([
        f"== {name} ==",
        f"  verified tasks per hour   {number(s['verified_per_hour'])}   ({s['verified_in_window']} in {s['window_s']:.0f} s, {s['late']} more ended later)",
        f"  attempted / verified      {s['attempted']} / {s['verified']}   pass rate {number(s['pass_rate'], percent)}, "
        f"95% interval {number(low, percent)} to {number(high, percent)}   cut off by the harness: {s['cut_off']}",
        f"  by kind                   " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in s["kinds"].items()),
        f"  failures                  " + (", ".join(f"{k} {n}" for k, n in s["failures"].items()) or "none"),
        f"  completion tokens         {s['completion_tokens']} in all, {number(s['completion_per_s'])} per second in the window",
        f"  prompt tokens             {s['prompt_tokens']}, {number(s['cached_share'], percent)} from the cache",
        f"  share of agent time       " + ", ".join(f"{k} {x:.1%}" for k, x in s["share"].items()) +
        ("" if s["server_timings"] else "   (no server timings: prefill includes queueing in the server)"),
        f"  time to first content     p50 {number(s['first_content_p50_ms'])} ms, p95 {number(s['first_content_p95_ms'])} ms",
        f"  tool calls                {s['tool_calls']}, error rate {number(s['tool_error_rate'], percent)} {s['tool_verdicts']}, "
        f"replies without a call {s['replies_without_call']}",
        f"  requests                  {s['requests']}, errors {s['request_errors']}, 503 answers {s['queue_rejections']}"])


def summary_text(rows):
    ports = next(r for r in rows if r["type"] == "run")["ports"]
    out = [show(f"port {port}", summarize(rows, port)) for port in ports]
    if len(ports) > 1:
        out.append(show("all ports", summarize(rows)))
    end = next((r for r in rows if r["type"] == "end"), None)
    if end is None:
        out.append("WARNING: the run did not end properly. The numbers are incomplete.")
    else:
        out += [f"NOTE: {text}. The rates of this run are too low." for text in end["notes"]] + ([f"FAULT: {end['fault']}. Do not use this run."] if end["fault"] else [])
    return "\n".join(out)


# ---- A second try ----

def unsolved(path, seed=None, kinds=None):
    """The tasks an ended run tried and did not verify: {source, seed, kinds, cut, tasks: [{order, cycle, task, sha, used_s}]}.

    Tasks cut off by the harness were not finished attempts, so they are left out and counted in `cut`.
    A file with one JSON object of the same shape, as `second_opinion.py failures` writes it, works too.
    """
    data = Path(path).read_bytes()
    rows = [json.loads(line) for line in data.splitlines()] if data.count(b"\n{") else [json.loads(data)]
    head = rows[0]
    if head.get("type") == "run":
        end = rows[-1]
        if end["type"] != "end" or end["fault"] or end["notes"]:
            raise ValueError(f"{path}: the run did not end properly")
        if len(head["ports"]) != 1 and head["same_order"]:
            raise ValueError(f"{path}: several ports ran the same tasks, so a task has more than one result")
        tasks = [r for r in rows if r["type"] == "task"]
        out = dict(seed=head["seed"], kinds=head["kinds"], cut=sum(r["failure"] in UNCOUNTED for r in tasks),
                   tasks=[dict(order=r["order"], cycle=r["cycle"], task=r["task"], sha=r["sha"], used_s=r["wall_s"])
                          for r in sorted(tasks, key=lambda r: r["order"]) if not r["verified"] and r["failure"] not in UNCOUNTED])
    elif isinstance(head.get("tasks"), list) and "seed" in head and "kinds" in head:
        out = dict(seed=head["seed"], kinds=head["kinds"], cut=head.get("cut", 0), tasks=head["tasks"])
    else:
        raise ValueError(f"{path}: neither a result file nor a task list")
    for name, value in (("seed", seed), ("kinds", kinds)):
        if value is not None and out[name] != value:
            raise ValueError(f"{path}: made with {name} {out[name]}, this run has {value}")
    return dict(source=str(path), sha256=hashlib.sha256(data).hexdigest(), **out)


# ---- Commands ----

def selfcheck(seed, cycles=1, quiet=False):
    """Returns the number of tasks with problems."""
    failed = 0
    for cycle in range(cycles):
        for task in bank(seed + cycle):
            bad, note = check_task(task)
            failed += bool(bad)
            if bad or not quiet:
                print(f"{'FAIL' if bad else 'ok':4} seed {seed + cycle} {task.id:32} level {task.level}  {len(task.files)} files, "
                      f"{task.lines:4} lines  {note}", *bad, sep="\n     " if bad else "", flush=True)
    return failed


def write_bank(seed, out):
    """Visible and hidden parts go to separate folders, with a manifest of hashes."""
    out.mkdir(parents=True)
    tasks = bank(seed)
    for task in tasks:
        write_tree(out / "visible" / task.id, {**{f"project/{k}": v for k, v in task.files.items()}, "prompt.txt": task.prompt + "\n"})
        write_tree(out / "hidden" / task.id, {**{f"tests/{k}": v for k, v in task.hidden.items()},
                                              **{f"reference/{k}": v for k, v in task.solution.items()},
                                              **{f"careless/{k}": v for k, v in task.careless.items()}})
    manifest = [dict(id=t.id, kind=t.kind, level=t.level, about=t.about, files=len(t.files), lines=t.lines, sha256=t.sha) for t in tasks]
    (out / "manifest.json").write_text(json.dumps(dict(seed=seed, sha256=bank_sha(tasks), tasks=manifest), indent=1) + "\n")
    return manifest


def run(args):
    if args.duration is None and args.tasks is None and not args.only and not args.bank:
        raise ValueError("give --duration, --tasks or both, or --only or --bank")
    if args.attempt and not args.temperature:
        raise ValueError("--attempt changes the sampling seed, and at temperature 0 there is no sampling")
    if args.step_seeds and not args.temperature:
        raise ValueError("--step-seeds changes the sampling seeds, and at temperature 0 there is no sampling")
    args.jobs = None
    if args.bank:
        import realjobs
        args.jobs = realjobs.load(args.bank)
    args.chosen = unsolved(args.only, args.seed, args.kinds) if args.only else None
    if args.total_budget is not None and (not args.only or any(t.get("used_s") is None for t in args.chosen["tasks"])):
        raise ValueError("--total-budget needs --only with the time that each first try used")
    if args.only:
        Order(args.seed, args.kinds, args.chosen["tasks"], args.jobs)      # Refuses a list from another bank before anything is written.
    if len(set(args.port)) != len(args.port):
        raise ValueError("every --port needs its own server")
    sandbox_selftest()
    if not args.skip_selfcheck and (selfcheck(args.seed, quiet=True) if args.jobs is None else
                                    any(realjobs.check_job(job.job, job.masks) for job in args.jobs)):
        raise SandboxError("selfcheck failed, so no result could be trusted")
    path = outside_git(args.output)
    args.work = Path(args.work or path.parent).resolve()
    outside_git(args.work / "x")
    if args.keep:
        args.keep = args.keep.resolve()
        outside_git(args.keep / "x")
        if any(args.keep.iterdir()):
            raise ValueError(f"{args.keep} is not empty")
    with path.open("x") as out:
        load = Load(args, out)
        load.write(dict(type="run", ports=args.port, agents=args.agents, duration=args.duration, tasks=args.tasks, grace=args.grace,
                        seed=args.seed, bank_sha=bank_sha(bank(args.seed) if args.jobs is None else args.jobs), bank=args.bank and str(args.bank), kinds=args.kinds, same_order=args.same_order, model=args.model,
                        effort=args.effort, temperature=args.temperature, max_steps=args.max_steps, max_tokens=args.max_tokens,
                        max_context=args.max_context, task_timeout=args.task_timeout, max_retries=args.max_retries,
                        tool_delay=args.tool_delay, attempt=args.attempt, step_seeds=args.step_seeds, total_budget=args.total_budget,
                        max_test_timeouts=args.max_test_timeouts, sandboxes=args.sandboxes, limits=dict(LIMITS, wall=WALL),
                        only=args.chosen and dict({k: args.chosen[k] for k in ("source", "sha256", "cut")}, tasks=len(args.chosen["tasks"])),
                        prefix_sha=bench.digest(json.dumps([SYSTEM, TOOLS]).encode()), wall_clock=time.time()))
        load.go()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    print(summary_text(rows))
    return int(bool(load.fault or load.notes))      # A note means that agents stopped early.


def positive(kind):
    def parse(text):
        value = kind(text)
        if not value > 0:
            raise argparse.ArgumentTypeError("must be above zero")
        return value
    return parse


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    one = sub.add_parser("selfcheck", help="Prove every task in the sandbox")
    one.add_argument("--seed", type=int, default=MASTER)
    one.add_argument("--cycles", type=positive(int), default=1, help="Also check the banks of the next seeds, which a long run uses")
    one = sub.add_parser("tasks", help="Write the bank for inspection")
    one.add_argument("--seed", type=int, default=MASTER)
    one.add_argument("--out", type=Path, required=True, help="New folder")
    one = sub.add_parser("summary", help="Print the numbers of a finished run")
    one.add_argument("file", type=Path)
    one.add_argument("--json", action="store_true")
    one = sub.add_parser("run", help="Put load on one or more servers")
    one.add_argument("--port", type=int, action="append", required=True, help="Loopback port. Repeat for more servers")
    one.add_argument("--agents", type=positive(int), default=1, help="Agents per port")
    one.add_argument("--duration", type=positive(float), help="Seconds during which new tasks start. Also the window of the rates")
    one.add_argument("--tasks", type=positive(int), help="Stop after this many tasks (per port with --same-order)")
    one.add_argument("--grace", type=float, help="Cut tasks off this many seconds after --duration. Default: let them end")
    one.add_argument("--output", type=Path, required=True, help="New JSON lines file outside any Git tree")
    one.add_argument("--work", type=Path, help="Folder for workspaces. Default: next to the output")
    one.add_argument("--keep", type=Path, help="Empty or new folder that keeps every final workspace and conversation")
    one.add_argument("--seed", type=int, default=MASTER)
    one.add_argument("--kinds", type=lambda s: s.split(","), help="Comma-separated subset of " + ",".join(KINDS) +
                     ", or with --bank of " + ",".join(JOB_KINDS) + ". Default: all")
    one.add_argument("--bank", type=Path, metavar="FILE", help="Take the jobs of this file of realjobs.py instead of the generated tasks, each once")
    one.add_argument("--attempt", type=int, default=0, help="Number of this try. Each number samples with other seeds. Tasks and order stay")
    one.add_argument("--step-seeds", action="store_true",
                     help="Each step of a task samples with its own seed (from the task's seed and the step number). "
                          "Default: the task's one seed at every step, as in every run before this option existed")
    one.add_argument("--only", type=Path, metavar="FILE",
                     help="Only the tasks that this ended run did not verify (its result file, or a list from second_opinion.py failures)")
    one.add_argument("--same-order", action="store_true", help="Every port gets the same tasks in the same order")
    one.add_argument("--model", default="qwen4-35b-a3b")
    one.add_argument("--effort", default="none", help="reasoning_effort of every request")
    one.add_argument("--temperature", type=float, default=0.6, help="Above 0 also sends seed, top_k 20 and top_p 0.95, as bench2.py does")
    one.add_argument("--max-steps", type=positive(int), default=24)
    one.add_argument("--max-tokens", type=positive(int), default=4096, help="Output limit of one step")
    one.add_argument("--max-context", type=positive(int), help="Stop a task when the server reports more prompt tokens than this")
    one.add_argument("--task-timeout", type=positive(float), default=900,
                     help="Seconds for one task: queueing, prefill, thinking, tools and retries. Only the final grading comes after it")
    one.add_argument("--total-budget", type=positive(float), help="With --only: a task gets at most this minus the time its first try used")
    one.add_argument("--max-test-timeouts", type=positive(int),
                     help="End a task after this many run_tests calls in a row that hit a time limit. Default: no cap")
    one.add_argument("--timeout", type=positive(float), default=300, help="Seconds without data before a request fails")
    one.add_argument("--max-retries", type=int, default=120, help="Retries of one request after HTTP 503")
    one.add_argument("--sandboxes", type=positive(int), default=4, help="Sandboxes at the same time. Waiting for one counts as tool time")
    one.add_argument("--tool-delay", type=float, default=0.0,
                     help="Extra seconds for every run_tests call, as a slow build or test suite would take. Counts as tool time")
    one.add_argument("--skip-selfcheck", action="store_true", help="Skip the check of the first bank before the run")
    args = cli.parse_args(argv)
    try:
        if args.command == "summary":
            rows = [json.loads(line) for line in args.file.read_text().splitlines()]
            if args.json:
                ports = next(r for r in rows if r["type"] == "run")["ports"]
                print(json.dumps({"all": summarize(rows), **{str(p): summarize(rows, p) for p in ports}}, indent=1))
            else:
                print(summary_text(rows))
            return 0
        if args.command == "tasks":
            for t in write_bank(args.seed, args.out):
                print(t["sha256"], t["id"], f"level {t['level']}, {t['files']} files, {t['lines']} lines: {t['about']}")
            return 0
        if args.command == "selfcheck":
            sandbox_selftest()
            failed = selfcheck(args.seed, args.cycles)
            print(f"{failed} tasks with problems, {args.cycles} bank(s) checked")
            return int(bool(failed))
        kinds = JOB_KINDS if args.bank else KINDS
        args.kinds = args.kinds or list(kinds)
        if not set(args.kinds) <= set(kinds):
            cli.error(f"--kinds must come from {','.join(kinds)}")
        if args.attempt < 0:
            cli.error("--attempt counts from 0")
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
        return run(args)
    except (SandboxError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
