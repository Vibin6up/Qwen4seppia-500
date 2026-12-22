"""Workforce controller: leases, jobs, verification, one integration ref, and one engine per card.

One process owns one directory: an append-only journal, a bare Git clone per repository, job
folders and a Unix socket. A planner speaks eight operations over that socket: offer, acquire,
submit, status, cancel, result, decide, release. It never sees a card, a port or a path. There
is no TCP listener. FakeDriver plays scripted engines. QueuedDriver runs real ones, one per card.

Every change is one journal line, flushed and fsynced before it is acted on or acknowledged.
The state is exactly the journal replayed through `apply`, so a killed controller continues from
the last whole line. `Controller.tick` does all timed work and never blocks on an engine or check.

  python3 pool.py serve --dir DIR --fake SCRIPT.json      scripted engines, no GPU
  python3 pool.py serve --dir DIR --config CONFIG.json    real engines. WARNING: `acquire` then uses the GPU
  python3 pool.py call DIR OPERATION '{"field": "value"}'
  python3 pool.py stop --dir DIR --config CONFIG.json     no controller left: stop the engines DIR proves to be ours

DIR must be new, or one that an earlier controller made, and lie outside any Git tree. SCRIPT.json:

  {"repos": {"demo": {"path": "/abs/repo", "branch": "main", "paths": ["**"],
                      "checks": {"unit": {"argv": ["python3", "-m", "unittest"], "expected": 1}}}},
   "cards": [{"card": "card0"}, {"card": "card1", "speech": true}],
   "jobs": {"job-1": [{"seconds": 2, "tools": [{"tool": "read", "path": "a.py"}]},
                      {"seconds": 1, "patch": {"a.py": "x = 2\\n"}, "summary": "done"}]}}

CONFIG.json has `repos` as above, `engine` (see QueuedDriver) and optionally `warm_s` (600: how long a released
engine stays loaded), `ram_gib` (28: available RAM for a first engine, and 18 more for each that still loads), `lease_s`,
`restarts` (0; 1 allows one new start after a crash) and `disclosure`. Its checks are {"suite": "visible"} or
{"suite": "/abs/folder", "private": true, "expected": 9}, run in the agentload sandbox. Whatever ends `serve`, it first
stops the engines that are provably ours. Only kill -9 cannot: then the engines go on, `serve` with the same DIR and
CONFIG adopts them, `stop` ends them, and systemd ends them after `life_s`.

A stop rule, or an engine death that `restarts` does not cover, quarantines the card: this DIR starts nothing on it any
more. Read DIR/engines/trouble.jsonl, then use `serve --clear-quarantine` or a new DIR.

A request is one JSON line with `op`, `token`, `request_id` and, after acquire, `lease` and `epoch`.
`call` adds the token and a request_id. WARNING: LocalChecks runs a check without a sandbox. It is
for scripted patches only, and the controller refuses it for a driver whose patches a model writes.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import copy
import fcntl
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

# ---- Tables: roles, limits, legal state changes ----

Role = collections.namedtuple("Role", "context reserve wait_s rate ceiling_s cap steps writes")
ROLES = dict(review=Role(32768, 4096, 10, 40, 300, 4, 12, False),
             fix=Role(65536, 8192, 15, 40, 900, 3, 20, True),
             deep=Role(131072, 8192, 30, 25, 2700, 2, 40, True))      # `steps` only feeds forecasts
STEP_S, STEP_TOKENS = 1.85, 300                 # Card time and output of a typical step
PARK_BASE, PARK_TOKEN, PARK_BUDGET = 63 << 20, 10560, 3 << 30
MAX_HISTORIES, PROFILE_CONTEXT = 4, 262144
COLD_START_S, START_LIMIT_S = 90, 300
RAM_START_GIB, ENGINE_GIB = 28, 18              # Available RAM to start one engine, and what each loaded one takes

LEASE_S, IDLE_S, LOST_S, OFFER_S = 4 * 3600, 600, 600, 60
HANG_S, CANCEL_S, CRASH_WINDOW_S = 60, 10, 600
KEEP_S = 7 * 86400
GIT_S = 30                                      # For one Git command. They run under the controller's lock
ENDING_S = 150                                  # For an orderly end. After it the engines are stopped directly
# Refused before the launch: nothing of ours ran, so the next lease may try again.
REFUSALS = {"card_identity", "card_reserved", "card_busy", "speech_active", "service_state_changed", "unit_exists",
            "port_taken", "binary_changed", "ram", "stopped"}
# An engine that failed without a stop rule. Every other reason is a stop rule and never leads to a new start.
RETRY = {"engine_crash", "engine_exited", "engine_hang", "turn_timeout", "start_failed", "start_timeout", "no_tool_call"}
MAX_ATTEMPTS, MAX_BAD, MAX_CHECKS, MAX_LIVE = 2, 3, 2, 64
CALLS_PER_MINUTE = 1200
TASK_BYTES, EXTRA_BYTES, LINE_BYTES, TOOL_CHARS = 32 << 10, 256 << 10, 1 << 20, 16384
POLL_S = 0.05

JOB_MOVES = dict(
    waiting_dep={"queued", "failed", "cancelled", "expired"},
    queued={"running", "failed", "cancelled", "expired"},
    running={"verifying", "failed", "cancelling", "cancelled", "expired", "interrupted"},
    cancelling={"cancelled"},
    interrupted={"queued", "held"},
    verifying={"done", "failed", "cancelled"},
    done={"accepted", "rejected", "held"},
    held={"accepted", "rejected", "held"},
    accepted=set(), rejected=set(), cancelled=set(), failed=set(), expired=set())
FINAL = {state for state, after in JOB_MOVES.items() if not after}
DECIDABLE = {"done", "held"}
WAITING = {"waiting_dep", "queued"}
CARD_MOVES = dict(
    FREE={"STARTING"},
    STARTING={"SERVING", "FAILED", "DRAINING", "FREE", "UNCERTAIN"},
    SERVING={"WARM", "FAILED", "DRAINING", "FREE", "UNCERTAIN"},
    WARM={"SERVING", "FAILED", "DRAINING", "FREE", "UNCERTAIN"},    # A ready engine that no lease uses
    DRAINING={"RELEASING", "FAILED", "FREE", "UNCERTAIN"},
    RELEASING={"FREE", "UNCERTAIN"},
    FAILED={"RELEASING", "FREE", "UNCERTAIN"},
    UNCERTAIN={"FREE"})                         # Only when the card is proven empty, at or after a restart
QUESTIONS = {"ambiguous_requirement", "missing_context", "scope_too_narrow", "other"}


class Refuse(Exception):
    """A planner-visible error: a code from the design and optional fields."""

    def __init__(self, code, **fields):
        super().__init__(code)
        self.body = dict(ok=False, error=code, **fields)


class ToolError(Exception):
    """A message for the worker. The job goes on."""


class GitError(Exception):
    pass


class GitTimeout(GitError):
    """Git did not end in GIT_S. What it was asked to do may or may not have happened."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def outside_git(path):
    """Runtime state stays out of any Git tree. Checks the folder itself too, and creates nothing."""
    path = Path(path).resolve()
    for folder in (path, *path.parents):
        if (folder / ".git").exists() or all((folder / x).exists() for x in ("HEAD", "objects", "refs")):
            raise ValueError(f"{path} is inside a Git tree. Choose a directory outside it.")
    return path


# ---- Paths and scopes. A scope is a list of path prefixes: "src/a/**" and "src/a" mean the same. ----

def path_parts(path):
    """Components of a clean relative path, or ValueError. `.git` is never a legal component."""
    parts = path.split("/") if isinstance(path, str) else [""]
    if any(p in ("", ".", "..") or p.lower() == ".git" for p in parts) or re.search(r"[\x00-\x1f\\]", path):
        raise ValueError(f"not a clean relative path: {path!r}")
    return tuple(parts)


def scope_parts(pattern):
    """The prefix a scope pattern names. "**" is the whole tree. Other wildcards are refused."""
    if pattern == "**":
        return ()
    parts = path_parts(pattern[:-3] if isinstance(pattern, str) and pattern.endswith("/**") else pattern)
    if any(c in part for part in parts for c in "*?["):
        raise ValueError(f"only a trailing /** is supported: {pattern!r}")
    return parts


def in_scope(path, scope):
    parts = tuple(path.split("/"))
    return any(parts[:len(p)] == p for p in map(scope_parts, scope))


def overlap(one, two):
    """True if some path can lie in both scopes: one prefix starts with the other."""
    return any(a[:len(b)] == b[:len(a)] for a in map(scope_parts, one) for b in map(scope_parts, two))


# ---- Journal and state. `apply` is the only function that changes durable state. ----

class Journal:
    """JSON lines, one fsync per record, one owner. `probe(when, record)` is the kill point of the tests."""

    def __init__(self, path, probe=None):
        self.probe = probe or (lambda when, record: None)
        self.broken = False
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self.fd)
            raise ValueError("another controller owns this directory") from None
        with open(os.dup(self.fd), "rb") as f:
            f.seek(0)
            data = f.read()
        whole = data.rfind(b"\n") + 1
        self.records = [json.loads(line) for line in data[:whole].splitlines()]
        if [r["seq"] for r in self.records] != list(range(1, len(self.records) + 1)):
            raise ValueError(f"{path} is damaged: record numbers are not consecutive")
        if whole < len(data):           # A torn last line was never acknowledged or acted on.
            os.ftruncate(self.fd, whole)
        os.fsync(self.fd)
        folder = os.open(Path(path).parent, os.O_RDONLY)
        os.fsync(folder)
        os.close(folder)

    def append(self, record):
        if self.broken:
            raise OSError("the journal failed earlier")
        self.probe("before", record)
        self.broken = True              # Until the record is safely down
        data = json.dumps(record, separators=(",", ":")).encode() + b"\n"
        while data:
            data = data[os.write(self.fd, data):]
        os.fsync(self.fd)
        self.broken = False
        self.probe("after", record)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.broken = True


def new_state():
    return dict(seq=0, lease=None, leases={}, jobs={}, cards={}, repos={}, replies={}, accept=None)


def new_job(spec, record):
    return dict(id=spec["job_id"], spec=spec, digest=record["digest"], state=record["state"],
                base=spec["base"] if isinstance(spec["base"], str) else None, last_card=None, order=record["seq"], lease=record["lease"], attempt=0, card=None, steps_used=0, tokens_used=0,
                seconds_used=0, context_used=0, submitted_at=record["t"], queued_at=record["t"], queue_s=0,
                last_event="submitted", stopped_by=None, patch=None, tree=None, checks=[], scope_ok=None,
                outside=[], reason=None, outcome=None, integrated=None, summary="", questions=[], attempts=[],
                keep=False, partial=None)


def move(table, item, state, name):
    if state is None:
        return
    if state != item["state"] and state not in table[item["state"]] or state == item["state"] and not table[state]:
        raise ValueError(f"illegal change of {name}: {item['state']} -> {state}")
    item["state"] = state


def apply(s, r):
    """Apply one journal record to the state. Used live and on replay, so both give the same state."""
    kind = r["kind"]
    if kind == "repo":
        s["repos"][r["alias"]] = dict(tip=r["tip"], moves=0)
    elif kind == "lease":
        s["lease"] = r["lease"]
        s["leases"][r["lease"]] = dict(lease=r["lease"], epoch=1, state="active", cards=r["cards"], mode=None,
                                       expires_at=r["expires_at"], reason=None, ended_at=None, handback=None,
                                       changed=r["seq"])
    elif kind == "lease_set":           # New epoch, draining, ended
        lease = s["leases"][r["lease"]]
        lease.update(r["set"], changed=r["seq"])
        if lease["state"] == "ended":
            lease["ended_at"], s["lease"] = r["t"], None
    elif kind == "card":
        card = s["cards"].setdefault(r["card"], dict(state="FREE", failed_at=[], retry=False))
        move(CARD_MOVES, card, r["state"], r["card"])
        card.update({k: r[k] for k in ("unit", "failed_at", "retry", "why", "started", "until", "quarantine") if k in r}, since=r["t"])
        if s["lease"]:
            s["leases"][s["lease"]]["changed"] = r["seq"]
    elif kind == "job":
        s["jobs"][r["spec"]["job_id"]] = new_job(r["spec"], r)
    elif kind == "job_set":
        job = s["jobs"][r["job"]]
        move(JOB_MOVES, job, r["set"].get("state"), r["job"])
        if "state" in r["set"]:
            job["last_event"] = r["set"]["state"]
        job.update(r["set"])
    elif kind == "accept_begin":        # Decision taken, nothing moved
        s["accept"] = dict(job=r["job"], request=r["request"], tip=r["tip"], new=None)
    elif kind == "accept_intent":       # The next action is the compare-and-swap of the ref
        s["accept"]["new"] = r["new"]
    elif kind == "accept_result":
        job = s["jobs"][r["job"]]
        move(JOB_MOVES, job, r["state"], r["job"])
        job.update(outcome=r["outcome"], integrated=r["commit"], last_event=r["outcome"])
        if r["moved"]:
            repo = s["repos"][job["spec"]["repo"]]
            repo.update(tip=r["commit"], moves=repo["moves"] + 1)
        s["accept"] = None
    elif kind != "restart":
        raise ValueError(f"unknown journal record {kind!r}")
    if "job" in r or kind == "job":
        s["jobs"][r["job"] if "job" in r else r["spec"]["job_id"]]["changed"] = r["seq"]
    if "reply" in r:
        s["replies"][r["reply"]["id"]] = dict(digest=r["reply"]["digest"], body=r["reply"]["body"])
    s["seq"] = r["seq"]


# ---- Git. A private bare clone per repository. The owner's repository is only ever fetched from. ----

class Repo:
    REF = "refs/pool/integration"
    SOURCE = "refs/pool/source/"

    def __init__(self, folder, config):
        self.folder, self.config = Path(folder), config
        self.source = Path(config["path"])
        if not self.source.is_absolute() or not self.source.is_dir():
            raise ValueError(f"repository path must be an existing absolute folder: {self.source}")
        for name, check in config["checks"].items():
            if "suite" in check:
                if check["suite"] != "visible" and not Path(check["suite"], "hidden_checks.py").is_file():
                    raise ValueError(f"check {name!r}: suite is \"visible\" or a folder with hidden_checks.py")
            elif not callable(check.get("call")) and not (strings(check.get("argv")) and check["argv"]):
                raise ValueError(f"check {name!r} needs an argv list")
        for pattern in config.get("paths", ["**"]):
            scope_parts(pattern)
        self.env = dict(PATH=os.environ.get("PATH", "/usr/bin"), HOME="/nonexistent", LC_ALL="C",
                        GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null", GIT_CONFIG_NOSYSTEM="1",
                        GIT_CEILING_DIRECTORIES=str(self.folder.parent), GIT_TERMINAL_PROMPT="0",
                        GIT_ALLOW_PROTOCOL="file", GIT_NO_REPLACE_OBJECTS="1", GIT_LITERAL_PATHSPECS="1",
                        GIT_AUTHOR_NAME="pool", GIT_AUTHOR_EMAIL="pool@localhost",
                        GIT_COMMITTER_NAME="pool", GIT_COMMITTER_EMAIL="pool@localhost")
        if not (self.folder / "HEAD").exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            self.git("init", "--quiet", "--bare", "--template=", str(self.folder))
        self.fetch()

    def git(self, *args, data=None, cwd=None, okay=(0,), **env):
        command = ["git", "-c", "core.hooksPath=/dev/null", "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args]
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL if data is None else subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, cwd=cwd or self.folder, env=dict(self.env, GIT_DIR=str(self.folder), **env),
                                 start_new_session=True)
        try:
            out, err = child.communicate(data, GIT_S)
        except subprocess.TimeoutExpired:   # Git and its helpers, which hold the same pipes. SIGTERM lets it remove its lock files.
            for number in (signal.SIGTERM, signal.SIGKILL):
                with contextlib.suppress(ProcessLookupError, subprocess.TimeoutExpired):
                    os.killpg(child.pid, number)
                    child.communicate(timeout=2)
            raise GitTimeout(f"git {args[0]}: no end after {GIT_S} s") from None
        done = subprocess.CompletedProcess(command, child.returncode, out, err)
        if done.returncode not in okay:
            raise GitError(f"git {args[0]}: {done.stderr.decode('utf-8', 'replace').strip()[-300:]}")
        return done

    def text(self, *args, **more):
        return self.git(*args, **more).stdout.decode().strip()

    def fetch(self):
        self.git("fetch", "--quiet", "--no-tags", "--no-write-fetch-head", str(self.source),
                 f"+HEAD:{self.SOURCE}HEAD", f"+refs/heads/*:{self.SOURCE}heads/*")

    def first_tip(self):
        branch = self.config.get("branch")
        return self.text("rev-parse", "--verify", self.SOURCE + (f"heads/{branch}" if branch else "HEAD"))

    def has(self, commit):
        if self.git("cat-file", "-e", commit + "^{commit}", okay=(0, 1, 128)).returncode == 0:
            return True
        self.fetch()                    # The owner may have committed since the last look.
        return self.git("cat-file", "-e", commit + "^{commit}", okay=(0, 1, 128)).returncode == 0

    def ref(self):
        return self.text("rev-parse", "--verify", "--quiet", self.REF, okay=(0, 1)) or None

    def swap(self, new, old):
        """Compare-and-swap of the integration ref. `old` None means the ref must not exist."""
        return self.git("update-ref", "--no-deref", self.REF, new, old or "0" * len(new), okay=(0, 1, 128)).returncode == 0

    def tree(self, treeish):
        return self.text("rev-parse", "--verify", treeish + "^{tree}")

    def export(self, treeish, folder, scope=("**",)):
        """Plain files of one tree, without .git. Returns the exported names. Outside links are refused."""
        folder = Path(folder)
        folder.mkdir(parents=True)
        with tempfile.TemporaryDirectory(prefix="index-", dir=self.folder.parent) as index:
            env = dict(GIT_INDEX_FILE=index + "/index", GIT_WORK_TREE=str(folder), cwd=folder)
            self.git("read-tree", treeish, **env)
            entries = [e.split("\t", 1) for e in os.fsdecode(self.git("ls-files", "-s", "-z", **env).stdout).split("\0") if e]
            names = [name for info, name in entries if not info.startswith("160000") and in_scope(name, scope)]
            self.git("checkout-index", "-z", "--stdin", data=b"".join(os.fsencode(n) + b"\0" for n in names), **env)
        top = os.path.realpath(folder)
        for name in names:
            if (folder / name).is_symlink() and not os.path.realpath(folder / name).startswith(top + "/"):
                raise GitError(f"a link leads outside the tree: {name}")
        return names

    def collect(self, base, folder, names):
        """The folder as a tree on top of `base`. Returns {tree, patch, files, added, removed, paths, unsafe}."""
        found = set(names)
        for at, folders, files in os.walk(folder, followlinks=False):
            here = Path(at)
            for name in files + [d for d in folders if (here / d).is_symlink()]:
                mode = os.lstat(here / name).st_mode
                path = (here / name).relative_to(folder).as_posix()
                path_parts(path)        # ValueError on .git and control characters
                if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
                    raise GitError(f"special file: {path}")
                found.add(path)
            if ".git" in (d.lower() for d in folders):
                raise GitError("a .git folder appeared in the workspace")
        with tempfile.TemporaryDirectory(prefix="index-", dir=self.folder.parent) as index:
            env = dict(GIT_INDEX_FILE=index + "/index", GIT_WORK_TREE=str(folder), cwd=folder)
            self.git("read-tree", base, **env)
            self.git("update-index", "--add", "--remove", "--replace", "-z", "--stdin",
                     data=b"".join(os.fsencode(n) + b"\0" for n in sorted(found)), **env)
            tree = self.text("write-tree", **env)
        diff = ("diff-tree", "-r", "--no-renames", "--no-ext-diff", "--no-textconv")
        raw = os.fsdecode(self.git(*diff, "-z", "--raw", base, tree).stdout).split("\0")[:-1]
        counts = [line.split("\t")[:2] for line in
                  os.fsdecode(self.git(*diff, "-z", "--numstat", base, tree).stdout).split("\0") if line]
        return dict(tree=tree, paths=raw[1::2], files=len(counts),
                    unsafe=[p for info, p in zip(raw[::2], raw[1::2]) if info.split()[1] in ("120000", "160000")],
                    patch=self.git(*diff, "-p", "--binary", "--full-index", base, tree).stdout,
                    added=sum(int(a) for a, _ in counts if a != "-"), removed=sum(int(b) for _, b in counts if b != "-"))

    def patched(self, tip, patch):
        """The tree of `tip` with the patch applied, or None if it does not apply."""
        with tempfile.TemporaryDirectory(prefix="index-", dir=self.folder.parent) as index:
            env = dict(GIT_INDEX_FILE=index + "/index")
            self.git("read-tree", tip, **env)
            if self.git("apply", "--cached", "--whitespace=nowarn", "-", data=patch, okay=(0, 1, 128), **env).returncode:
                return None
            return self.text("write-tree", **env)

    def commit(self, tree, parent, message, when):
        stamp = f"@{int(when)} +0000"
        return self.text("commit-tree", tree, "-p", parent, data=message.encode(),
                         GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)


# ---- Worker tools: a fixed set, on one folder. No shell. ----

def tool_path(root, path):
    """A path in the workspace. No link is followed."""
    at = Path(root)
    try:
        os.fsencode(path)               # ValueError for half characters
        for part in path_parts(path):
            at = at / part
            if os.path.lexists(at) and stat.S_ISLNK(os.lstat(at).st_mode):
                raise ToolError(f"path goes through a link: {path!r}")
    except (TypeError, ValueError, OSError) as error:
        raise ToolError(f"path not allowed: {path!r}") from error
    return at


def tool_names(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file() and not p.is_symlink())


def tool_text(root, path):
    try:
        return tool_path(root, path).read_text()
    except (OSError, UnicodeDecodeError) as error:
        raise ToolError(f"cannot read {path}") from error


def tool_write(root, scope, path, content):
    at = tool_path(root, path)
    if not in_scope(path, scope):
        raise ToolError(f"outside the write scope: {path}")
    try:
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_text(content)
    except (OSError, ValueError) as error:
        raise ToolError(f"cannot write {path}") from error
    return "written"


def tool_edit(root, scope, path, old, new):
    text = tool_text(root, path)
    if not old or text.count(old) != 1:
        raise ToolError(f"`old` must occur exactly once in {path}")
    return tool_write(root, scope, path, text.replace(old, new))


def tool_search(root, text):
    hits = []
    for name in tool_names(root):
        try:
            hits += [f"{name}:{n}: {line[:200]}" for n, line in enumerate(tool_text(root, name).splitlines(), 1) if text in line]
        except ToolError:
            continue
    return "\n".join(hits[:50]) or "no match"


# Name: argument names, then the function of (root, write scope, arguments). All arguments are text.
TOOLS = dict(
    list=((), lambda root, scope: "\n".join(tool_names(root))),
    search=(("text",), lambda root, scope, text: tool_search(root, text)),
    read=(("path",), lambda root, scope, path: tool_text(root, path)),
    edit=(("path", "old", "new"), tool_edit),
    write=(("path", "content"), tool_write),
    run_check=(("name",), None))                # Run by the controller, see Controller._tools


def usable_call(call):
    """True for a known tool with exactly its text arguments."""
    return (isinstance(call, dict) and isinstance(call.get("tool"), str) and call["tool"] in TOOLS
            and set(call) == {"tool", *TOOLS[call["tool"]][0]} and all(isinstance(v, str) for v in call.values()))


# ---- Checks ----

class LocalChecks:
    """Runs named checks as plain local processes or Python callables. NO SANDBOX: scripted patches only.

    The interface for any runner: `sandboxed`, and three methods that never block.
      start(check, folder)  starts one check on a private copy of the tree and returns a handle
      poll(handle)          None while it runs, then {ok, ran, output, stopped}
      stop(handle)          kills it. Safe to call at any time
    `check` is the owner's entry: {"argv": [...]} or {"call": function(folder) -> (ok, ran)}, plus `expected`.
    A command reports its test count with a last output line such as {"ran": 57}. Otherwise it counts as one.

    SandboxChecks is the runner for patches that a model wrote.
    """
    sandboxed = False

    def start(self, check, folder):
        if "call" in check:
            try:
                ok, ran = check["call"](Path(folder))
            except Exception as error:      # A broken check is a failed check.
                return dict(result=dict(ok=False, ran=0, output=repr(error), stopped=None))
            return dict(result=dict(ok=bool(ok), ran=ran, output="", stopped=None))
        out = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(check["argv"], cwd=folder, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    env=dict(PATH="/usr/bin:/bin", LC_ALL="C.UTF-8", PYTHONDONTWRITEBYTECODE="1"))
        except OSError as error:
            out.close()
            return dict(result=dict(ok=False, ran=0, output=str(error), stopped="did not start"))
        return dict(proc=proc, out=out)

    def poll(self, handle):
        if "result" not in handle and handle["proc"].poll() is not None:
            end = handle["out"].seek(0, 2)
            handle["out"].seek(max(0, end - 65536))
            text = handle["out"].read().decode("utf-8", "replace")
            handle["out"].close()
            ok = handle["proc"].returncode == 0
            try:
                ran = int(json.loads(text.strip().splitlines()[-1])["ran"])
            except (IndexError, KeyError, TypeError, ValueError):
                ran = int(ok)
            handle["result"] = dict(ok=ok, ran=ran, output=text, stopped=None)
        return handle.get("result")

    def stop(self, handle):
        if "result" not in handle:
            if handle["proc"].poll() is None:       # Our own child, in its own process group
                os.killpg(handle["proc"].pid, signal.SIGKILL)
                handle["proc"].wait()
            handle["out"].close()
            handle["result"] = dict(ok=False, ran=0, output="", stopped="stopped")


class SandboxChecks:
    """Runs test suites in the agentload sandbox: no network, no home folder, limits on memory, time and processes.

    A check is {"suite": "visible"} for the test_*.py files of the tree, or {"suite": "/abs/folder"} with a
    hidden_checks.py that the worker must not see. Mark the second kind `private`. `expected` is its test count.
    """
    sandboxed = True

    def __init__(self):
        import agentload
        agentload.sandbox_selftest()
        self.load = agentload
        # bwrap dies with the THREAD that started it, and a planner's connection thread ends early.
        self.spawner = concurrent.futures.ThreadPoolExecutor(1)

    def start(self, check, folder):
        if "suite" not in check:
            return dict(result=dict(ok=False, ran=0, output="this check has no sandboxed form", stopped="did not start"))
        try:
            return self.spawner.submit(self._spawn, None if check["suite"] == "visible" else check["suite"], folder).result()
        except OSError as error:
            return dict(result=dict(ok=False, ran=0, output=str(error), stopped="did not start"))

    def _spawn(self, hidden, folder):
        nonce, out = secrets.token_hex(16), tempfile.TemporaryFile()
        proc = subprocess.Popen(self.load.sandbox_command(folder, hidden, self.load.RUNNER), stdin=subprocess.PIPE,
                                stdout=out, stderr=subprocess.STDOUT)
        with contextlib.suppress(BrokenPipeError), proc.stdin:
            proc.stdin.write(json.dumps(dict(self.load.LIMITS, nonce=nonce, hidden=hidden is not None)).encode() + b"\n")
        return dict(proc=proc, out=out, nonce=nonce, ends=time.monotonic() + self.load.WALL)

    def poll(self, handle):
        if "result" in handle:
            return handle["result"]
        big = os.fstat(handle["out"].fileno()).st_size > self.load.OUTPUT_BYTES
        if handle["proc"].poll() is None:
            if not big and time.monotonic() < handle["ends"]:
                return None
            self.stop(handle, "too much output" if big else "time")
            return handle["result"]
        handle["out"].seek(0)
        text, nonce = handle["out"].read(self.load.OUTPUT_BYTES).decode("utf-8", "replace"), handle["nonce"]
        handle["out"].close()
        marks = dict(re.findall(rf"^{nonce}(start|end)(\{{.*\}})$", text, re.M))
        end = json.loads(marks["end"]) if "end" in marks and not big else None
        ran = end["ran"] if end else 0
        handle["result"] = dict(ok=bool(end) and ran > 0 and not end["bad"] and not end["skipped"], ran=ran,
                                output=re.sub(rf"\n?{nonce}(?:start|end)\{{.*\}}\n?", "", text),
                                stopped=None if end else "too much output" if big else "the tests did not end" if "start" in marks else "the sandbox did not start")
        return handle["result"]

    def stop(self, handle, why="stopped"):
        if "result" not in handle:
            handle["proc"].kill()           # Its own PID namespace, so everything in it dies too.
            handle["proc"].wait()
            handle["out"].close()
            handle["result"] = dict(ok=False, ran=0, output="", stopped=why)


# ---- Facts about this machine, and the only two actions on it: start one unit, stop one unit ----

class Host:
    """Every method raises on any doubt (HOST_ERRORS). Nothing here guesses. Tests replace this class."""

    def run(self, *argv, timeout=15):
        return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=True).stdout.strip()

    def hostname(self):
        return socket.gethostname()

    def gpu(self, uuid):
        """Identity, load and compute processes of one card."""
        row = self.run("nvidia-smi", "-i", uuid, "--format=csv,noheader,nounits",
                       "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.free,power.limit,temperature.gpu")
        index, name, bus, used, free, watts, heat = map(str.strip, row.split(","))
        apps = self.run("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits")
        pids = [int(pid) for gpu, pid in (line.split(",") for line in apps.splitlines()) if gpu.strip() == uuid]
        return dict(index=int(index), uuid=name, bus=bus, used=int(used), free=int(free), watts=float(watts), heat=float(heat), pids=pids)

    def unit(self, name):
        """What systemd knows about one user unit. A unit it does not know is reported as inactive."""
        text = self.run("systemctl", "--user", "show", name, "-p", "ActiveState,InvocationID,Description,ExecStart")
        facts = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        if not facts.get("ActiveState"):
            raise ValueError(f"no state for unit {name}")
        return dict(alive=facts["ActiveState"] not in ("inactive", "failed"), state=facts["ActiveState"],
                    invocation=facts.get("InvocationID", ""), description=facts.get("Description", ""), command=facts.get("ExecStart", ""))

    def in_unit(self, pid, unit):
        """The kernel adds " (deleted)" for a process that is just ending in a unit that is gone."""
        lines = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        return any(unit + ".service" in line.removesuffix(" (deleted)").split("/") for line in lines)

    def holders(self, path):
        """Process IDs that hold a flock on this file, read from /proc/locks. Takes no lock itself."""
        info = os.stat(path)
        key = f"{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:{info.st_ino}"
        for _ in range(5):                  # The kernel hands this file out in pages. A lock that ends elsewhere meanwhile
            rows = [line.split() for line in Path("/proc/locks").read_text().splitlines()]      # can hide ours from one read.
            found = [int(row[4]) for row in rows if row[1] == "FLOCK" and row[5] == key]
            if found:
                break
        return found

    def listening(self, port):
        rows = [line.split() for name in ("tcp", "tcp6") for line in Path("/proc/net", name).read_text().splitlines()[1:]]
        return any(row[3] == "0A" and int(row[1].rsplit(":", 1)[1], 16) == port for row in rows)

    def memory(self, name):
        return int(re.search(rf"^{name}:\s+(\d+) kB$", Path("/proc/meminfo").read_text(), re.M)[1]) / 1024 ** 2

    def ram_gib(self):
        return self.memory("MemAvailable")

    def swap_free_gib(self):
        return self.memory("SwapFree")

    def start_unit(self, argv):
        self.run("systemd-run", "--user", "--quiet", "--collect", *argv, timeout=20)

    def stop_unit(self, name):
        self.run("systemctl", "--user", "stop", name, timeout=40)


HOST_ERRORS = (OSError, subprocess.SubprocessError, ValueError, LookupError, TypeError)


class Trouble(Exception):
    """A lifecycle step failed. The text is a reason code."""


class Cut(Exception):
    """A turn was ended from our side: cancel, stop or timeout."""


def engine_command(config, port):
    """The jail command line for one engine: the profile of serve.py, resolved paths, the pinned binary."""
    import serve
    serve.ROOT = Path(config["root"]) / "assets"
    flags, env = serve.command(config.get("profile", "fable"), port, config.get("ctx", PROFILE_CONTEXT),
                               config.get("vision", True), build=config.get("build"))
    flags += config.get("flags", [])
    env.update(config.get("env", {}))

    def real(text):                         # The jail binds real paths only.
        return str(Path(text).resolve(strict=True)) if text.startswith("/") else text
    flags, env = [real(x) for x in flags], {k: real(v) for k, v in env.items()}
    binds = [serve.ROOT / "UD-IQ4_XS", serve.ROOT / "dflash2"] + [serve.ROOT / "mmproj-F16.gguf"] * config.get("vision", True)
    binds = [real(str(p)) for p in binds] + [v for v in env.values() if v.startswith("/")]
    return [real(config["jail"]), "--sha256", config["sha256"], *(x for p in binds for x in ("--ro", p)),
            *(x for k, v in env.items() for x in ("--setenv", f"{k}={v}")), "--", *flags]


SYSTEM_TEXT = """You are a careful software engineer. You work on one small project through tools.
Look at the files first, make the change that is asked for, run a check if there is one, and call finish when you are done.
Paths are relative to the project folder. Some checks are not visible to you, so follow the written requirements in full.
Prefer edit for small changes in existing files. Every reply must contain at least one tool call."""
TOOL_TEXTS = dict(list="List all files", search="Find a text in all files", read="Read a text file",
                  edit="Replace one piece of text in a file. old must occur exactly once",
                  write="Create a file or replace its whole content", run_check="Run one named check and return its output",
                  finish="End the task")


def tool_schema(name, args, optional=None):
    text = dict(type="string")
    return dict(type="function", function=dict(name=name, description=TOOL_TEXTS[name], parameters=dict(
        type="object", properties={**{a: text for a in args}, **(optional or {})}, required=list(args), additionalProperties=False)))


# The text and the order of these are part of the engine's cached prefix. Never vary them.
SCHEMAS = [tool_schema(name, args) for name, (args, _) in TOOLS.items()] + [
    tool_schema("finish", ("summary",), dict(question=dict(type="string", enum=sorted(QUESTIONS))))]


def worker_messages(request):
    first, *rest = request["messages"]
    scope = (f"You may write only here: {', '.join(request['write_scope'])}." if request["write_scope"] else
             "This is a review: change nothing and put what you find in the summary.")
    checks = f"Checks for run_check: {', '.join(request['checks']) or 'none'}."
    return [dict(role="system", content=SYSTEM_TEXT), dict(first, content=f"{first['content']}\n\n{scope}\n{checks}"), *rest]


def worker_reply(events):
    """One finished stream as the controller's reply. Anything but clean tool calls is `malformed`, with a note for the model."""
    import bench2
    import qualify
    row, message = bench2.digest_events({}, events), qualify.message_from(events)
    calls = message.get("tool_calls") or []
    reply = dict(kind="reply", output_tokens=row["n"], prompt_tokens=row["prompt"] or 0, cached=row["cached"],
                 timings=row.get("timings"), message=message, ids=[], calls=[])
    cut = " The reply was cut off at the output limit, so make smaller edits" if row["finish"] == "length" else ""
    if not calls:
        return dict(reply, malformed="no tool call", note="there was no tool call. Go on with the tools, or call finish." + cut)
    bad = []
    for n, call in enumerate(calls):
        call["id"] = call["id"] or f"call_{n}"
        reply["ids"].append(call["id"])
        args, reasons = qualify.parse_call(call["function"], SCHEMAS)
        bad += reasons
        if reasons:
            try:
                qualify.strict_json(call["function"]["arguments"])
            except ValueError:              # A server refuses a history with broken arguments, so this reply is dropped.
                reply.update(message=None, ids=[])
                break
        elif call["function"]["name"] == "finish":
            reply.update(final=True, summary=args["summary"], question=args.get("question"))
        else:
            reply["calls"].append(dict(args, tool=call["function"]["name"]))
    if bad:
        return dict({k: v for k, v in reply.items() if k != "final"}, calls=[], malformed="; ".join(bad)[:2000], note="; ".join(bad)[:300] + cut)
    return reply


# ---- Engine drivers. FakeDriver has the same methods. ----

class QueuedDriver:
    """One single-session engine per card, as a transient user unit in the jail, one request at a time.

    The driver interface: no method blocks for long, because the controller calls them under its lock.
    Starting, stopping, watching and every request run in threads of their own. The queue is the
    controller's, longest wait first, so `begin` for a busy engine is an error.

    The unit itself holds the card's lease lock (`flock -n LEASE jail ...`), so lock and engine live and
    die together, and a second engine on a card cannot start, whatever this process believes.
    `folder` gets one record and one log per unit, turns.jsonl and trouble.jsonl.

    config = {hostname, root, jail, build, sha256, profile?, ctx?, vision?, flags?, env?, life_s?, turn_s?, cards: [
              {card, uuid, index, bus, watts, port, lease, speech?: {hold, units}}], units?: {name: "active" | "inactive"}}
    `root` holds assets/ and runs/. `lease` is an existing .lock file. A .json file beside it is someone's record.
    A card with `speech` is offered only while the hold file exists and none of the speech units is alive.
    """
    model_written = True            # Patches come from a model, so the check runner must be sandboxed
    MODEL = "qwen4-35b-a3b"
    IDLE_MIB, FREE_MIB, MAX_HEAT, MIN_RAM_GIB = 300, 23000, 85, 4      # The limits of the benchmark launcher
    MAX_SWAP_GIB = 1                                    # Growth of used swap after the engines have loaded
    READY_S, LAUNCH_S, SETTLE_S, POLL_S = 240, 25, 60, .25
    IDLE_S = CANCEL_S + 2       # Only a backstop: the controller gives up on a cancelled turn after CANCEL_S
    ILL = re.compile(rb"out of memory|OUT_OF_MEMORY|CUDA_ERROR|cudaError|GPU has fallen|\bXid\b|terminate called", re.I)

    def __init__(self, config, folder, host=None, watch_s=2.0, ram_gib=RAM_START_GIB):
        self.config, self.folder, self.host, self.need_gib = config, Path(folder), host or Host(), ram_gib
        self.life_s, self.turn_s = config.get("life_s", 6 * 3600), config.get("turn_s", 300)
        self.places = {c["card"]: c for c in config["cards"]}
        for key in ("card", "uuid", "port", "lease"):
            if len({c[key] for c in config["cards"]}) < len(config["cards"]):
                raise ValueError(f"two cards share one {key}")
        for c in config["cards"]:
            if Path(c["lease"]).name != c["uuid"] + ".lock":
                raise ValueError(f"{c['card']}: the lease file must be named after the card's uuid")
        if not re.fullmatch(r"[0-9a-f]{64}", config["sha256"]):
            raise ValueError("sha256 must pin the engine binary")
        self.commands = {name: engine_command(config, place["port"]) for name, place in self.places.items()}
        self.profile_id = "queued-" + digest([config["sha256"], engine_command(config, 1024)])[:12]
        self.engines, self.turns, self.seen, self.swap = {}, {}, {}, (None, 0)
        self.doubts, self.ended_units = collections.defaultdict(list), collections.defaultdict(list)     # Filled by shutdown
        self.over = False                   # Set by shutdown: no launch any more
        self.launching, self.files, self.ended = threading.Lock(), threading.Lock(), threading.Event()
        self.look()
        self.watcher = threading.Thread(target=self._watch, args=(watch_s,), daemon=True)
        self.watcher.start()

    def close(self):
        """End the threads that look. Engines stay as they are."""
        self.ended.set()
        self.watcher.join()

    # -- What the controller asks --

    def cards(self):
        """[{card, other, speech}] as last seen. A card that was not seen lately counts as someone else's."""
        fresh = time.monotonic() - 30
        return [dict(card=name, other=row["other"] or row["at"] < fresh, speech=row["speech"]) for name, row in self.seen.items()]

    def ram_gib(self):
        """Available host RAM, less what our loading engines have not taken yet. 0 if unknown."""
        try:
            return self.host.ram_gib() - ENGINE_GIB * self._loading()
        except HOST_ERRORS:
            return 0

    def start(self, card, unit):
        """Begin a cold start as `unit`. Called once per unit name."""
        old = self.engines.get(card)
        if old and old.released is not True:
            raise RuntimeError("a second engine on one card")
        self.turns.pop(card, None)
        self._run(self._new(card, unit), self._bring_up)

    def ready(self, card):
        """None while starting, True after a real generation with a tool call, False when the start failed."""
        return dict(ready=True, failed=False).get(self.engines[card].phase)

    def trouble(self, card):
        """Why this engine must not go on, or None."""
        engine = self.engines.get(card)
        return engine and engine.trouble

    def diagnose(self, card, why):
        """The controller gives up on this engine. Read its log to the end, leave a trouble row, return the reason.
        None if there was no failure: never launched, or stopped by us."""
        engine = self.engines[card]
        if engine.trouble is None and engine.launched and not engine.clean:
            self._fail(engine, why)
        return engine.trouble

    def died(self, card, asked):
        """After an adoption that was not "ours": why the engine ended by itself, or None. If its stop had been
        `asked` for, its end needs no reason, and only a device error in its log counts."""
        engine = self.engines[card]
        if not engine.dead:
            return None
        with contextlib.suppress(OSError):
            self._log_ill(engine)
        if engine.ill or not asked:
            self._fail(engine, "device_error" if engine.ill else "engine_exited")
        return engine.trouble

    def adopt(self, card, unit):
        """After a controller restart: "ours", "gone" or "unknown". Gone needs proof: no unit, no process, no lock."""
        engine = self._new(card, unit)
        try:
            record = json.loads((self.folder / f"{unit}.json").read_text())
            engine.__dict__.update({k: record[k] for k in ("nonce", "invocation", "launched_at", "phase")}, launched=True)
            engine.clean = record["released"] is True and record["trouble"] != "device_error"    # Our own stop: it did not die.
            engine.moved = record["uuid"] != engine.place["uuid"]
            known = not engine.moved and (record["unit"], record["card"], record["command"]) == (unit, card, digest(self.commands[card]))
        except HOST_ERRORS:                 # Killed before the record: then there was no launch either.
            known = False
        try:
            while not self.host.unit(unit)["alive"] and time.time() < engine.launched_at + self.LAUNCH_S and engine.phase == "launching":
                time.sleep(self.POLL_S)     # An orphaned systemd-run may still be at work.
            if not self.host.unit(unit)["alive"]:
                engine.dead = engine.launched and not engine.clean
                empty = not engine.moved and self._empty(engine)
                engine.phase, engine.released = "stopped", empty or None
                return "gone" if empty else "unknown"
            why = self._foreign(engine, loaded=engine.phase == "ready") if known else "identity"
        except HOST_ERRORS as error:
            why = f"facts unreadable: {error!r}"
        if why:
            engine.phase, engine.released = "stopped", None
            self._note("trouble", card=card, unit=unit, why="adopt: " + why)
            return "unknown"
        if engine.phase == "ready":         # The old controller's request may still run. Wait for an idle engine.
            turn = self.turns[card] = self._new_turn(cut="cancel")
            threading.Thread(target=self._settle, args=(engine, turn), daemon=True).start()
        elif engine.phase in ("launching", "launched"):
            engine.phase = "launched"
            self._run(engine, self._bring_up)
        else:                               # Its start had failed, or its stop had begun.
            engine.phase, engine.trouble = "failed", "start_failed"
        return "ours"

    def begin(self, card, request):
        """Send one turn. `request` = {job, attempt, step, role, max_tokens, messages, tools, write_scope, checks}."""
        engine = self.engines[card]
        if card in self.turns or engine.phase != "ready":
            raise RuntimeError("one request at a time, on a ready engine")
        body = dict(self._body(worker_messages(request), request["max_tokens"]), temperature=0.6, top_k=20, top_p=0.95,
                    seed=int(digest([request["job"], request["attempt"]])[:7], 16))
        turn = self.turns[card] = self._new_turn(**{k: request[k] for k in ("job", "attempt", "step")})
        threading.Thread(target=self._turn, args=(engine, turn, body), daemon=True).start()

    def poll(self, card):
        """{kind: busy, progress} | {kind: reply, output_tokens, prompt_tokens, and calls [{tool, ...}] or malformed
        or final true with summary, question} | {kind: cancelled} | {kind: crash}. A reply may carry the model's own
        `message`, the `ids` of its calls and a `note` for the model."""
        turn = self.turns.get(card)
        if turn is None:
            return dict(kind="crash")
        if turn.result is None:
            return dict(kind="busy", progress=turn.events)
        return self.turns.pop(card).result

    def cancel(self, card):
        """Cancel the current turn, if any. poll reports cancelled once the engine says that it is idle."""
        if card in self.turns:
            self._cut(self.turns[card], "cancel")

    def stop(self, card):
        """Begin stopping our unit. Repeating it is harmless."""
        engine = self.engines.get(card)
        if engine and not engine.stopping and engine.phase != "stopped":
            engine.stopping = True
            if card in self.turns:
                self._cut(self.turns[card], "stop")
            threading.Thread(target=self._take_down, args=(engine,), daemon=True).start()

    def stopped(self, card):
        """True when the card is proven empty, False while stopping, None when the facts disagree."""
        engine = self.engines.get(card)
        return engine.released if engine else None

    def shutdown(self):
        """The last act, however the controller came to its end: stop every unit that a record in our folder proves
        to be ours, by nonce and InvocationID, and nothing else. Blocks. Returns {card: proven empty} for the cards that
        had an engine or a record in doubt. `report` tells about every card."""
        with self.launching:                # A planner's waiting call may still tick the controller.
            self.over = True
        engines = {e.unit: e for e in list(self.engines.values())}
        for path in self.folder.glob("pool-*.json"):
            card = None
            try:
                record = json.loads(path.read_text())
                if record["unit"] in engines or record["released"] is True:
                    continue
                card = str(record["card"])
                if card not in self.places:
                    self.doubts[card].append(f"{path.stem} ran on it, but CONFIG has no such card")
                    continue
                if self.host.unit(record["unit"])["alive"] or time.time() < record["launched_at"] + self.LAUNCH_S:
                    engine = engines[record["unit"]] = self._blank(record["card"], record["unit"])
                    engine.__dict__.update({k: record[k] for k in ("nonce", "invocation", "launched_at")}, launched=True, phase="launched",
                                           moved=record["uuid"] != self.places[card]["uuid"])
            except HOST_ERRORS as error:
                self._note("trouble", unit=path.stem, why=f"shutdown: {error!r}")
                named = [card] if card else [c for c in self.places if path.stem.startswith(f"pool-{c}-")]
                for name in named or self.places:
                    self.doubts[name].append(f"{path.stem} could not be judged: {error!r}")

        def end(engine):
            if engine.released is False and self.engines.get(engine.card) is engine:
                self.stop(engine.card)
                while engine.released is False:
                    time.sleep(self.POLL_S)
            if engine.released is not True and engine.launched:     # Given up before, or known from its record only
                engine.stopping, engine.thread = True, None
                self._take_down(engine)
        threads = [threading.Thread(target=end, args=(e,)) for e in engines.values()]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for engine in engines.values():
            if engine.released is not True:
                why = "it ran on another card than CONFIG says" if engine.moved else "its unit is not proven ours, or did not end, or the card is not empty"
                self.doubts[engine.card].append(f"{engine.unit}: {why}")
            elif engine.launched:
                self.ended_units[engine.card].append(engine.unit)
        return {c: c not in self.doubts for c in sorted({e.card for e in engines.values()} | set(self.doubts))}

    def report(self):
        """After shutdown: {card: {proven, found}} for every card of CONFIG and every other card that a record names."""
        rows = {}
        for card in (*self.places, *(c for c in self.doubts if c not in self.places)):
            doubts = list(self.doubts.get(card, []))
            if card in self.places:
                try:
                    place = self.places[card]
                    if not self._empty(SimpleNamespace(place=place)):
                        gpu = self.host.gpu(place["uuid"])
                        doubts.append(f"the card is not empty: processes {gpu['pids']}, {gpu['used']} MiB, lease held by "
                                      f"{self.host.holders(place['lease'])}, port open: {self.host.listening(place['port'])}")
                except HOST_ERRORS as error:
                    doubts.append(f"the card cannot be read: {error!r}")
            units = self.ended_units.get(card)
            rows[card] = dict(proven=not doubts, found="NOT PROVEN: " + "; ".join(doubts) if doubts else
                              f"stopped {', '.join(units)}, card free" if units else "nothing of ours found, card free")
        return rows

    # -- Records --

    def _blank(self, card, unit):
        return SimpleNamespace(
            card=card, unit=unit, place=self.places[card], nonce=secrets.token_hex(16), invocation=None, launched=False,
            sure=False, launched_at=0, phase="new", trouble=None, stopping=False, released=False, thread=None, misses=0,
            log_at=0, ill=False, clean=False, dead=False, moved=False, times={})

    def _new(self, card, unit):
        engine = self.engines[card] = self._blank(card, unit)
        return engine

    def _run(self, engine, step):
        engine.thread = threading.Thread(target=step, args=(engine,), daemon=True)
        engine.thread.start()

    def _save(self, engine, **new):
        """Write the record of one unit, then change the engine: what others can see here is already on disk."""
        self.folder.mkdir(mode=0o700, exist_ok=True)
        keep = ("card", "unit", "nonce", "invocation", "launched_at", "phase", "trouble", "released", "times")
        data = dict({k: getattr(engine, k) for k in keep}, command=digest(self.commands[engine.card]), uuid=engine.place["uuid"], profile=self.profile_id)
        data.update(new)
        fresh = self.folder / f"{engine.unit}.json.new"
        with open(fresh, "w") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(fresh, self.folder / f"{engine.unit}.json")
        engine.__dict__.update(new)

    def _note(self, name, **row):
        """One line of evidence. A full disk must not stop a stop."""
        with self.files:
            try:
                self.folder.mkdir(mode=0o700, exist_ok=True)
                with open(self.folder / f"{name}.jsonl", "a") as f:
                    print(json.dumps(dict(t=time.time(), **row)), file=f, flush=True)
            except OSError as error:
                say(f"{name}: {error!r}: {row}", file=sys.stderr)

    # -- Facts --

    def _loading(self):
        return sum(e.launched and e.phase in ("launching", "launched") and not e.stopping for e in list(self.engines.values()))

    def _foreign(self, engine, loaded=True):
        """None if unit, lease lock and card process are all ours, else what is not. `loaded`: the process must be there."""
        unit = self.host.unit(engine.unit)
        if not unit["alive"]:
            return "engine_exited"
        if unit["description"] != "pool " + engine.nonce or engine.invocation not in (None, unit["invocation"]):
            return "identity"
        if self.config["sha256"] not in unit["command"]:
            return "identity"
        holders, pids = self.host.holders(engine.place["lease"]), self.host.gpu(engine.place["uuid"])["pids"]
        if loaded and not (holders and pids) or not all(self.host.in_unit(p, engine.unit) for p in holders + pids):
            return "ownership"
        engine.invocation, engine.sure = unit["invocation"], True
        return None

    def _empty(self, engine):
        """True if nothing of anyone is on this card: no process, idle memory, no lease lock, a closed port."""
        gpu = self.host.gpu(engine.place["uuid"])
        return not (gpu["pids"] or gpu["used"] >= self.IDLE_MIB or self.host.holders(engine.place["lease"])
                    or self.host.listening(engine.place["port"]))

    def _speech(self, place):
        speech = place.get("speech")
        return bool(speech) and (not Path(speech["hold"]).exists() or any(self.host.unit(u)["alive"] for u in speech["units"]))

    def look(self):
        """Read every card once. Any doubt makes the card someone else's."""
        for name, place in self.places.items():
            engine, row = self.engines.get(name), dict(other=True, speech=False)
            try:
                gpu, holders = self.host.gpu(place["uuid"]), self.host.holders(place["lease"])
                row["speech"] = self._speech(place)
                mine = engine and engine.released is False
                strange = [p for p in gpu["pids"] + holders if not (mine and self.host.in_unit(p, engine.unit))]
                row["other"] = bool(strange or Path(place["lease"]).with_suffix(".json").exists() or not self._same_card(place, gpu)
                                    or not mine and gpu["used"] >= self.IDLE_MIB)
            except HOST_ERRORS:
                pass
            self.seen[name] = dict(row, at=time.monotonic())

    def _same_card(self, place, gpu):
        return all(gpu[k] == place[k] for k in ("uuid", "index", "bus", "watts"))

    def _watch(self, every):
        while not self.ended.wait(every):
            self.look()
            swapped = self._swapped()
            for engine in list(self.engines.values()):
                if engine.phase == "ready" and not engine.stopping and not engine.trouble:
                    why = self._ill(engine) or swapped and "swap_growth"
                    if why and engine.phase == "ready" and not engine.stopping:
                        self._fail(engine, why)

    def _swapped(self):
        """The launcher's rule: used swap grew by more than 1 GiB since the present engines had loaded."""
        ready = {e.unit for e in list(self.engines.values()) if e.phase == "ready" and not e.stopping}
        try:
            free = self.host.swap_free_gib()
        except HOST_ERRORS:
            return False                    # The same file gives the available RAM, and that failure counts.
        if self._loading() or ready != self.swap[0]:
            self.swap = (ready, free)
        return self.swap[1] - free > self.MAX_SWAP_GIB

    def _fail(self, engine, why, **more):
        with contextlib.suppress(OSError):
            if engine.launched and self._log_ill(engine):   # An engine that died of a device error says so only here.
                why = "device_error"
        engine.trouble = why
        self._note("trouble", card=engine.card, unit=engine.unit, why=why, **more)

    def _ill(self, engine):
        """The stop rules, as a reason or None. Reads that fail count like failed health checks: two in a row."""
        try:
            why = self._foreign(engine)
            if why == "ownership":          # An engine that is just dying loses its lock before its unit ends.
                time.sleep(2 * self.POLL_S)
                why = self._foreign(engine)
            if why:
                return why
            gpu = self.host.gpu(engine.place["uuid"])
            if not self._same_card(engine.place, gpu):
                return "identity"
            if gpu["heat"] >= self.MAX_HEAT:
                return "temperature"
            if self.host.ram_gib() < self.MIN_RAM_GIB:
                return "ram_pressure"
            if self._log_ill(engine):
                return "device_error"
            healthy = engine.card in self.turns or self._answers(engine)    # A running turn has its own timeouts.
        except HOST_ERRORS:
            healthy = False
        engine.misses = 0 if healthy else engine.misses + 1
        return "health" if engine.misses >= 2 else None

    def _log_ill(self, engine):
        """Read what is new in the engine's log. Once ill, always ill."""
        try:
            with open(self.folder / f"{engine.unit}.log", "rb") as f:
                f.seek(engine.log_at)
                while data := f.read(1 << 20):
                    engine.ill = engine.ill or bool(self.ILL.search(data))
                    engine.log_at = max(engine.log_at, f.tell() - 64)       # A message may be cut in two.
        except FileNotFoundError:
            pass
        return engine.ill

    def _get(self, engine, path):
        conn = http.client.HTTPConnection("127.0.0.1", engine.place["port"], timeout=2)
        try:
            conn.request("GET", path)
            answer = conn.getresponse()
            if answer.status != 200:
                raise ValueError(f"HTTP {answer.status}")
            return json.loads(answer.read())
        finally:
            conn.close()

    def _answers(self, engine):
        """The launcher's health check: the endpoint serves the model we asked for."""
        try:
            return self._get(engine, "/v1/models")["data"][0]["id"] == self.MODEL
        except (*HOST_ERRORS, http.client.HTTPException):
            return False

    # -- Start and stop, in threads --

    def _admit(self, engine):
        """All conditions for a launch. Raises Trouble with the first that fails. Nothing has been touched yet."""
        place, host = engine.place, self.host
        gpu = host.gpu(place["uuid"])
        states = {name: "active" if host.unit(name)["alive"] else "inactive" for name in self.config.get("units", {})}
        with open(self.commands[engine.card][self.commands[engine.card].index("--") + 1], "rb") as f:
            binary = hashlib.file_digest(f, "sha256").hexdigest()
        for bad, why in ((host.hostname() != self.config["hostname"] or not self._same_card(place, gpu), "card_identity"),
                         (Path(place["lease"]).with_suffix(".json").exists() or host.holders(place["lease"]), "card_reserved"),
                         (gpu["pids"] or gpu["used"] >= self.IDLE_MIB or gpu["free"] <= self.FREE_MIB, "card_busy"),
                         (gpu["heat"] >= self.MAX_HEAT, "temperature"),
                         (self._speech(place), "speech_active"),
                         (states != self.config.get("units", {}), "service_state_changed"),
                         (host.unit(engine.unit)["alive"], "unit_exists"),
                         (host.listening(place["port"]), "port_taken"),
                         (binary != self.config["sha256"], "binary_changed"),
                         (host.ram_gib() < self.need_gib + ENGINE_GIB * self._loading(), "ram")):
            if bad:
                raise Trouble(why)

    def _launch(self, engine):
        with self.launching:                # One at a time, so that each sees the RAM the other will take.
            self._admit(engine)
            if engine.stopping or self.over:
                raise Trouble("stopped")
            self._save(engine, phase="launching", launched_at=time.time())
            engine.launched = True          # From here on the unit may exist, whatever systemd-run reports.
            log = str(self.folder.resolve() / f"{engine.unit}.log")
            limits = dict(RuntimeMaxSec=self.life_s, TimeoutStopSec=10, MemoryMax="28G", MemorySwapMax=0, UMask="0077",
                          StandardOutput="append:" + log, StandardError="append:" + log)
            self.host.start_unit(["--unit=" + engine.unit, "--description=pool " + engine.nonce,
                                  "-E", "CUDA_VISIBLE_DEVICES=" + engine.place["uuid"],
                                  *(x for k, v in limits.items() for x in ("-p", f"{k}={v}")),
                                  "/usr/bin/flock", "-n", engine.place["lease"], *self.commands[engine.card]])
            engine.sure = True              # systemd-run answered. A unit that is gone now does not appear later.
            self._save(engine, phase="launched")

    def _bring_up(self, engine):
        """Launch unless adopted, wait for health, prove ownership, then one real generation with a tool call."""
        try:
            if engine.phase == "new":
                self._launch(engine)
            end = time.monotonic() + self.READY_S
            while not self._answers(engine):
                why = self._foreign(engine, loaded=False)
                if why in ("engine_exited", "ownership"):
                    lost = [p for p in self.host.holders(engine.place["lease"]) if not self.host.in_unit(p, engine.unit)]
                    why = "card_reserved" if lost else why      # Our flock lost the race for the lease.
                why = why or engine.stopping and "stopped" or self._log_ill(engine) and "device_error"
                why = why or self.host.ram_gib() < self.MIN_RAM_GIB and "ram_pressure"
                why = why or self.host.gpu(engine.place["uuid"])["heat"] >= self.MAX_HEAT and "temperature"
                if why or time.monotonic() > end:
                    raise Trouble(why or "start_timeout")
                time.sleep(self.POLL_S)
            engine.times["healthy_s"] = round(time.time() - engine.launched_at, 3)
            why = self._foreign(engine)
            if why:
                raise Trouble(why)
            turn = self._new_turn()
            body = dict(self._body([dict(role="system", content=SYSTEM_TEXT), dict(role="user", content="Call the list tool now.")], 128),
                        temperature=0)
            events = self._stream(engine, turn, body, time.monotonic() + 60)
            engine.times["first_token_s"] = round(turn.first_at - engine.launched_at, 3)
            engine.times["warmup_first_ms"] = round(1000 * (turn.first_at - turn.at), 1)
            if [c["tool"] for c in worker_reply(events)["calls"]] != ["list"]:
                raise Trouble("no_tool_call")
            self._save(engine, phase="ready")
        except Exception as error:          # Whatever it was, this engine does not go into service.
            self._fail(engine, str(error.args[0]) if isinstance(error, Trouble) else "start_failed", detail=repr(error)[:600])
            engine.phase = "failed"

    def _take_down(self, engine):
        """Stop the unit if it is provably the one we started, then prove the card empty. Never stops anything else."""
        begun, released = time.time(), None
        try:
            if engine.thread:
                engine.thread.join()        # The start sees `stopping` between its steps, and each step is bounded.
            if not engine.launched:         # Refused before the launch: nothing of ours ever touched the card.
                released = True
                return
            end = time.monotonic() + self.SETTLE_S
            while released is None and time.monotonic() < end:
                try:
                    unit = self.host.unit(engine.unit)
                    if unit["alive"]:
                        if unit["description"] != "pool " + engine.nonce or engine.invocation not in (None, unit["invocation"]):
                            raise Trouble("identity")
                        self.host.stop_unit(engine.unit)
                    elif engine.moved:      # CONFIG now means another card, so its facts prove nothing here.
                        break
                    elif self._empty(engine) and (engine.sure or time.time() > engine.launched_at + self.LAUNCH_S):
                        released = True
                        break
                except HOST_ERRORS:
                    pass                    # Look again. Without a clean look the answer stays None.
                time.sleep(self.POLL_S)
            engine.times["release_s"] = round(time.time() - begun, 3)
            with contextlib.suppress(OSError):      # The watcher may not have seen its last words.
                if engine.trouble != "device_error" and self._log_ill(engine):
                    self._fail(engine, "device_error")
            try:
                self._save(engine, phase="stopped", released=released)
            except OSError as error:        # A full disk does not change what was proven.
                self._note("trouble", card=engine.card, unit=engine.unit, why=f"record: {error!r}")
        except Exception as error:
            released = None
            self._note("trouble", card=engine.card, unit=engine.unit, why=f"stop: {error!r}")
        finally:
            engine.phase, engine.released = "stopped", released

    # -- Turns, in threads --

    def _new_turn(self, cut=None, **names):
        return SimpleNamespace(names=names, at=time.time(), first_at=None, events=0, cut=cut, sock=None, result=None)

    def _body(self, messages, most):
        return dict(model=self.MODEL, messages=messages, max_tokens=most, reasoning_effort="none", stream=True,
                    stream_options=dict(include_usage=True), tools=SCHEMAS)

    def _cut(self, turn, why):
        turn.cut = turn.cut or why
        sock = turn.sock
        if sock:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)         # Wakes the reading thread. The engine sees us leave.

    def _stream(self, engine, turn, body, end):
        """One streaming request. Returns the events, or raises Cut, Trouble with an HTTP answer, or a network error."""
        conn, data = http.client.HTTPConnection("127.0.0.1", engine.place["port"], timeout=5), json.dumps(body).encode()
        events, pending = [], b""
        try:
            conn.connect()
            turn.sock = conn.sock           # Set before the look at `cut`, and _cut does it the other way round.

            def limit():
                if turn.cut:
                    raise Cut(turn.cut)
                left = end - time.monotonic()
                if left <= 0:
                    raise Cut("timeout")
                turn.sock.settimeout(left)
            limit()
            conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
            answer = conn.getresponse()
            if answer.status != 200:
                raise Trouble(f"http {answer.status}", answer.read(2000).decode("utf-8", "replace"))
            while True:
                limit()
                piece = answer.read1(1 << 16)
                if not piece:
                    break
                *lines, pending = (pending + piece).split(b"\n")
                for line in lines:
                    if line.startswith(b"data:") and b"[DONE]" not in line:
                        events.append(json.loads(line[5:]))
                        if "error" in events[-1]:
                            raise Trouble("http stream", json.dumps(events[-1])[:2000])
                        delta = [c.get("delta") or {} for c in events[-1].get("choices", [])]
                        if turn.first_at is None and any(d.get("content") or d.get("reasoning_content") or d.get("tool_calls") for d in delta):
                            turn.first_at = time.time()
                turn.events = len(events)
            limit()
            return [(0, event) for event in events]
        except (OSError, http.client.HTTPException) as error:
            if turn.cut or time.monotonic() >= end:
                raise Cut(turn.cut or "timeout") from error
            raise
        finally:
            turn.sock = None
            conn.close()

    def _turn(self, engine, turn, body):
        end, how = time.monotonic() + self.turn_s, None
        try:
            while True:
                try:
                    reply = worker_reply(self._stream(engine, turn, body, end))
                    break
                except Trouble as trouble:
                    if trouble.args[0] != "http 503" or time.monotonic() > end - 1:
                        raise
                    for _ in range(20):     # Busy with a request we cancelled a moment ago
                        if turn.cut:
                            raise Cut(turn.cut) from None
                        time.sleep(.05)
        except Cut as cut:
            how = str(cut)
            if how == "cancel":
                return self._settle(engine, turn)
            reply = dict(kind="crash")
            if how == "timeout" and not engine.trouble:
                self._fail(engine, "turn_timeout")
        except Trouble as trouble:
            how, text = trouble.args
            if "context_length" in text:    # The job is too long for its engine. The engine is fine.
                reply = dict(kind="reply", output_tokens=0, prompt_tokens=PROFILE_CONTEXT, calls=[])
            elif how.startswith("http 4"):
                reply = dict(kind="reply", output_tokens=0, prompt_tokens=0, malformed=text, note="the server refused the last request")
            else:
                reply = dict(kind="crash")
        except Exception as error:          # The connection broke or the stream made no sense: no more turns on this engine.
            how, reply = repr(error), dict(kind="crash")
        self._end_turn(engine, turn, reply, how)

    def _settle(self, engine, turn):
        """After a cancel: the engine must report that nothing runs or waits. Until then the turn stays busy."""
        end, reply = time.monotonic() + self.IDLE_S, dict(kind="crash")
        while time.monotonic() < end and not engine.stopping:
            try:
                state = self._get(engine, "/health")
                if (state["running"], state["waiting"]) == (0, 0):
                    reply = dict(kind="cancelled")
                    break
            except (*HOST_ERRORS, http.client.HTTPException):
                pass
            time.sleep(self.POLL_S / 5)
        self._end_turn(engine, turn, reply, "cancel")

    def _end_turn(self, engine, turn, reply, how):
        self._note("turns", card=engine.card, unit=engine.unit, **turn.names, at=turn.at, seconds=round(time.time() - turn.at, 4),
                   first_ms=turn.first_at and round(1000 * (turn.first_at - turn.at), 1), events=turn.events, kind=reply["kind"], how=how,
                   malformed="malformed" in reply, **{k: reply.get(k) for k in ("prompt_tokens", "output_tokens", "cached", "timings")})
        turn.result = reply


class FakeDriver:
    """Scripted engines. The object stands for the outside world, so tests keep it across a controller restart.

    script = {cards: [...], ram_gib, start_s, starts: {card: [true, false, ...]}, stop_s, cancel_s, jobs: {id: steps}}
    A key "id#2" scripts attempt 2. One step per turn: {seconds, output_tokens, prompt_tokens} and one of
      tools: [{tool, ...}]      tool calls
      patch: {path: text}       the last turn: writes these files, then ends (or `final: true` with no patch)
      fail: crash | hang | malformed | false_completion       crash and hang happen `times` times (1), then the
                                                              rest of the step is played
    After its last step a job simply ends.
    """
    profile_id = "fake-1"
    model_written = False
    life_s = float("inf")

    def __init__(self, script, clock):
        self.script, self.clock = script, clock
        self.units, self.turns, self.fired, self.log = {}, {}, collections.Counter(), []

    def cards(self):
        cards = self.script.get("cards") or [dict(card="card0"), dict(card="card1")]
        return [dict(card=c["card"], other=c.get("other", False), speech=c.get("speech", False)) for c in cards]

    def ram_gib(self):
        return self.script.get("ram_gib", 51)

    def start(self, card, unit):
        if card in self.units:
            raise RuntimeError("a second engine on one card")
        self.log.append(("start", card, unit))
        outcomes = self.script.get("starts", {}).get(card, [])
        nth = self.fired["start", card]
        self.fired["start", card] += 1
        self.turns.pop(card, None)
        self.units[card] = dict(unit=unit, at=self.clock.now(), good=outcomes[nth] if nth < len(outcomes) else True, stop=None)

    def ready(self, card):
        unit = self.units[card]
        return None if self.clock.now() < unit["at"] + self.script.get("start_s", 0) else unit["good"]

    def trouble(self, card):
        return self.script.get("trouble", {}).get(card)

    def diagnose(self, card, why):
        return why

    def died(self, card, asked):
        return None if asked else "engine_exited"

    def adopt(self, card, unit):
        known = self.units.get(card)
        return "gone" if known is None else "ours" if known["unit"] == unit else "unknown"

    def begin(self, card, request):
        if card in self.turns:
            raise RuntimeError("one request at a time per engine")
        self.log.append(("begin", card, request["job"], request["attempt"], request["step"]))
        jobs = self.script.get("jobs", {})
        steps = jobs.get(f"{request['job']}#{request['attempt']}", jobs.get(request["job"], []))
        step = steps[request["step"]] if request["step"] < len(steps) else dict(final=True)
        key = (request["job"], request["attempt"], request["step"])
        fail = step.get("fail")
        if fail in ("crash", "hang"):
            self.fired[key] += 1
            fail = fail if self.fired[key] <= step.get("times", 1) else None
        prompt = step.get("prompt_tokens", sum(len(m["content"]) for m in request["messages"]) // 4)
        self.turns[card] = dict(at=self.clock.now(), step=step, fail=fail, prompt=prompt, cancel=None)

    def poll(self, card):
        turn, now = self.turns.get(card), self.clock.now()
        if card not in self.units or turn is None:
            return dict(kind="crash")
        step = turn["step"]
        if turn["fail"] == "hang":
            return dict(kind="busy", progress=0)
        if turn["cancel"] is not None:
            if now < turn["cancel"] + self.script.get("cancel_s", 0):
                return dict(kind="busy", progress=now)
            del self.turns[card]
            return dict(kind="cancelled")
        if now < turn["at"] + step.get("seconds", 0):
            return dict(kind="busy", progress=now)
        del self.turns[card]
        if turn["fail"] == "crash":
            del self.units[card]
            return dict(kind="crash")
        reply = dict(kind="reply", output_tokens=step.get("output_tokens", STEP_TOKENS), prompt_tokens=turn["prompt"])
        if turn["fail"] == "malformed":
            return dict(reply, malformed="<tool_call>{not json")
        if turn["fail"] == "false_completion":
            return dict(reply, final=True, summary="All checks pass.")
        calls = step.get("tools", []) + [dict(tool="write", path=p, content=t) for p, t in step.get("patch", {}).items()]
        return dict(reply, calls=calls, final="patch" in step or not calls, summary=step.get("summary", ""),
                    question=step.get("question"))

    def cancel(self, card):
        if card in self.turns and self.turns[card]["cancel"] is None:
            self.turns[card]["cancel"] = self.clock.now()

    def stop(self, card):
        self.log.append(("stop", card))
        self.turns.pop(card, None)
        if card in self.units and self.units[card]["stop"] is None:
            self.units[card]["stop"] = self.clock.now()

    def stopped(self, card):
        unit = self.units.get(card)
        if unit and (unit["stop"] is None or self.clock.now() < unit["stop"] + self.script.get("stop_s", 0)):
            return False
        self.units.pop(card, None)
        return True


# ---- Admission ----

def parked_bytes(role):
    return PARK_BASE + PARK_TOKEN * (ROLES[role].context + ROLES[role].reserve)


def fits(on_card, role):
    """True if `role` may join the roles already on one card without breaking anyone's floor."""
    roles = [*on_card, role]
    turn_wait, served = (len(roles) - 1) * STEP_S, STEP_TOKENS / (STEP_S * len(roles))
    return (len(roles) <= MAX_HISTORIES
            and sum(map(parked_bytes, roles)) <= PARK_BUDGET
            and all(roles.count(r) <= ROLES[r].cap and turn_wait <= ROLES[r].wait_s and served >= ROLES[r].rate
                    and ROLES[r].context + ROLES[r].reserve <= PROFILE_CONTEXT for r in roles))


# ---- Request checking ----

def need(ok, field, message=None, code="invalid"):
    if not ok:
        raise Refuse(code, field=field, **({"message": message} if message else {}))


def whole(value, low, high):
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def strings(value, most=64):
    return isinstance(value, list) and len(value) <= most and all(isinstance(v, str) and v for v in value)


def size(text, field):
    """UTF-8 bytes of a text. JSON can carry half characters that no file can hold."""
    try:
        return len(text.encode())
    except UnicodeEncodeError as error:
        raise Refuse("invalid", field=field, message="not valid Unicode text") from error


def scopes(value, field):
    need(strings(value), field)
    for pattern in value:
        try:
            scope_parts(pattern)
        except ValueError as error:
            raise Refuse("invalid", field=field, message=str(error)) from error
    return sorted(set(value))


def normalise(spec, repos):
    """The job specification with every default filled in, or Refuse. Its digest decides idempotency."""
    known = {"job_id", "role", "repo", "base", "task", "read_scope", "write_scope", "checks", "extra_tests",
             "depends_on", "continues", "budget", "priority"}
    need(not set(spec) - known, ", ".join(sorted(set(spec) - known)), "unknown field")
    name = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    need(isinstance(spec.get("job_id"), str) and name.fullmatch(spec["job_id"]), "job_id")
    need(isinstance(spec.get("role"), str) and spec["role"] in ROLES, "role")
    role = ROLES[spec["role"]]
    need(isinstance(spec.get("repo"), str) and spec["repo"] in repos, "repo", code="out_of_scope")
    config = repos[spec["repo"]].config
    base = spec.get("base")
    after = isinstance(base, dict) and set(base) == {"after"} and isinstance(base["after"], str)
    need(after or isinstance(base, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base), "base", "full commit SHA or {after: job_id}")
    task = spec.get("task")
    need(isinstance(task, str) and task.strip() and size(task, "task") <= TASK_BYTES, "task")
    paths = config.get("paths", ["**"])
    write = scopes(spec.get("write_scope", []), "write_scope")
    read = scopes(spec.get("read_scope", paths), "read_scope")
    need(bool(write) == role.writes, "write_scope", "a review job writes nothing, other roles must name a scope")
    for field, scope in (("write_scope", write), ("read_scope", read)):
        inside = all(any(scope_parts(p)[:len(scope_parts(q))] == scope_parts(q) for q in paths) for p in scope)
        need(inside, field, code="out_of_scope")
    checks = spec.get("checks", [])
    need(strings(checks) and len(set(checks)) == len(checks), "checks")
    need(checks or not role.writes, "checks", "a job that writes needs at least one check")
    need(all(c in config["checks"] for c in checks), "checks", code="unknown_check")
    extra = spec.get("extra_tests", [])
    need(isinstance(extra, list) and len(extra) <= 20, "extra_tests")
    for item in extra:
        need(isinstance(item, dict) and set(item) == {"path", "content"} and isinstance(item["content"], str), "extra_tests")
        try:
            path_parts(item["path"])
        except (ValueError, TypeError) as error:
            raise Refuse("invalid", field="extra_tests", message="unusable path") from error
        need(in_scope(item["path"], paths), "extra_tests", code="out_of_scope")
    need(sum(size(x["content"], "extra_tests") + size(x["path"], "extra_tests") for x in extra) <= EXTRA_BYTES, "extra_tests")
    depends = spec.get("depends_on", [])
    need(strings(depends), "depends_on")
    need(spec.get("continues") is None or isinstance(spec["continues"], str), "continues")
    budget = spec.get("budget", {})
    most = dict(wall_s=role.ceiling_s, steps=200, output_tokens=1_000_000, check_s=3600)
    default = dict(wall_s=role.ceiling_s, steps=24, output_tokens=60000, check_s=300)
    need(isinstance(budget, dict) and not set(budget) - set(most), "budget")
    for key, value in budget.items():
        need(whole(value, 1, most[key]), f"budget.{key}", f"1 to {most[key]} for this role")
    need(whole(spec.get("priority", 0), -100, 100), "priority")
    return dict(job_id=spec["job_id"], role=spec["role"], repo=spec["repo"], base=base, task=task, read_scope=read,
                write_scope=write, checks=checks, extra_tests=extra, depends_on=sorted(set(depends)),
                continues=spec.get("continues"), budget={**default, **budget}, priority=spec.get("priority", 0))


# ---- Controller ----

class Clock:
    """Wall-clock time, because lease and retention times must survive a restart. Tests inject their own."""

    def now(self):
        return time.time()

    def wait(self, condition, seconds):
        condition.wait(seconds)


class Controller:
    """All state and rules. Thread-safe: every entry point takes one lock, and waiting releases it."""

    def __init__(self, folder, repos, driver, checks=None, clock=None, disclosure="D0", probe=None,
                 warm_s=0, ram_gib=RAM_START_GIB, lease_s=None, restarts=1, clear_quarantine=False):
        """warm_s: how long a released engine stays loaded. ram_gib: available host RAM needed to start a first engine.
        restarts: 1 allows one new start in ten minutes after a crash, 0 quarantines the card at once."""
        self.warm_s, self.ram_gib, self.lease_s, self.restarts = warm_s, ram_gib, lease_s or LEASE_S, restarts
        self.accept_due = None              # When to look at the ref again after a swap that Git did not finish
        self.settling = set()               # UNCERTAIN cards whose engine turned out to be ours, so it is being stopped
        self.folder = private_folder(folder)
        self.driver, self.checks, self.clock = driver, checks or LocalChecks(), clock or Clock()
        if driver.model_written and not self.checks.sandboxed:
            raise ValueError("model-written patches need a sandboxed check runner")
        if disclosure not in ("D0", "D1"):
            raise ValueError("disclosure is D0 or D1. D2 needs the secret scan, which is not built")
        self.disclosure = disclosure
        self.cond = threading.Condition(threading.RLock())
        self.journal = Journal(self.folder / "journal.jsonl", probe)
        self.state = new_state()
        try:
            self.token = load_token(self.folder / "token")
            for record in self.journal.records:
                apply(self.state, record)
            self.journal.records = None
            for name in set(self.state["repos"]) - set(repos):
                raise ValueError(f"the journal knows repository {name!r}, but the configuration does not")
            self.repos = {name: Repo(self.folder / "repos" / (name + ".git"), config) for name, config in repos.items()}
            # Memory only: lost in a crash, and rebuilt by _recover or simply asked for again.
            self.turns, self.runs, self.suites = {}, {}, []
            self.offers, self.replies, self.inflight = {}, collections.OrderedDict(), {}
            self.calls = collections.deque()
            self.last_call = self.idle_since = self.clock.now()
            with self.cond:
                self._recover()
                for name, card in self.state["cards"].items() if clear_quarantine else ():
                    if card.get("quarantine") and card["state"] == "FREE":
                        self.log("card", card=name, state=None, quarantine=None)
        except BaseException:
            self.journal.close()
            raise

    def close(self):
        """Stop our checks and let go of the journal. Engines stay as they are, as after a crash."""
        with self.cond:
            for suite in self.suites:
                if suite.handle:
                    self.checks.stop(suite.handle)
            self.journal.close()

    def failed(self):
        """True if the journal cannot be written. It is also marked broken during every write, so ask under the lock."""
        with self.cond:
            return self.journal.broken

    def retire(self):
        """The owner wants the cards back: end the lease now and keep nothing warm. True once every card is settled."""
        with self.cond:
            self.warm_s, lease = 0, self._live_lease()
            if lease and (lease["state"], lease["mode"]) != ("draining", "now"):
                self.log("lease_set", lease=lease["lease"], set=dict(state="draining", mode="now", reason="owner"))
            self.tick()
            return not self.state["lease"] and all(c["state"] in ("FREE", "UNCERTAIN") for c in self.state["cards"].values())

    def log(self, kind, reply=None, **fields):
        """Journal one record, then apply it. The caller acts only after this returns."""
        record = dict(seq=self.state["seq"] + 1, t=self.clock.now(), kind=kind, **fields)
        if reply:
            context, body = reply
            record["reply"] = dict(id=context["id"], digest=context["digest"], body=dict(body, ok=True))
        if kind in ("card", "job_set", "accept_result"):    # Refuse an illegal change before it is written.
            card = kind == "card"
            item = self._card(fields["card"]) if card else self.state["jobs"][fields["job"]]
            move(CARD_MOVES if card else JOB_MOVES, dict(item), fields.get("set", fields).get("state"), fields.get("job", kind))
        self.journal.append(record)
        apply(self.state, json.loads(json.dumps(record)))
        self.cond.notify_all()

    def job_set(self, job, reply=None, **values):
        """Change fields of a job. Only a change of `state` is checked against JOB_MOVES."""
        self.log("job_set", reply, job=job["id"], set=values)

    # -- Restart --

    def _recover(self):
        s = self.state
        for job in s["jobs"].values():
            missing = set(job["spec"]["checks"]) - set(self.repos[job["spec"]["repo"]].config["checks"])
            if missing and job["state"] not in FINAL:
                raise ValueError(f"job {job['id']} still needs the checks {sorted(missing)}")
        if s["seq"]:
            self.log("restart")
        for name, repo in self.repos.items():
            if name not in s["repos"]:
                self.log("repo", alias=name, tip=repo.first_tip())
            if repo.ref() is None and s["repos"][name]["moves"] == 0 and not (s["accept"] and s["accept"]["new"]):
                repo.swap(s["repos"][name]["tip"], None)
        if s["accept"]:                     # Row 17: compare the ref with what the intent recorded.
            self._accept_resolve()
        for name, card in s["cards"].items():
            if card["state"] != "FREE":
                self._adopt(name, card)
        for job in list(s["jobs"].values()):
            if job["state"] == "cancelling":
                self._cancelled(job)
            elif job["state"] == "running":
                self.job_set(job, state="interrupted", card=None, attempts=job["attempts"] + [
                    {k: job[k] for k in ("attempt", "steps_used", "tokens_used", "seconds_used")}])
            if job["state"] == "interrupted":
                budget = job["spec"]["budget"]
                left = (job["attempt"] < MAX_ATTEMPTS and job["steps_used"] < budget["steps"]
                        and job["tokens_used"] < budget["output_tokens"] and job["seconds_used"] < budget["wall_s"])
                self.job_set(job, state="queued" if left else "held", queued_at=self.clock.now(), context_used=0,
                             reason=None if left else "interrupted")
            elif job["state"] == "verifying":
                self._verify(job)           # The patch is safe on disk, so only the checks run again.

    def _adopt(self, name, card):
        """Rows 18 to 20: keep only an engine that is provably ours."""
        found, closed = self.driver.adopt(name, card.get("unit")), {}
        if found != "ours" and not card.get("quarantine"):      # Did it die while nobody watched?
            why = self.driver.died(name, asked=card["state"] not in ("STARTING", "SERVING", "WARM"))
            closed = dict(why=why, quarantine=why) if why and self._quarantine(why) else {}
        if found not in ("ours", "gone"):
            if card["state"] != "UNCERTAIN":
                self._uncertain(name, **(closed or dict(why="identity mismatch at restart")))
            elif closed:
                self.log("card", card=name, state=None, **closed)
        elif found == "gone":
            if closed:
                self.log("card", card=name, state="FREE", **closed)
            elif card["state"] != "FAILED" or card["retry"]:
                self.log("card", card=name, state="FREE")
        elif card["state"] in ("RELEASING", "FAILED", "UNCERTAIN"):
            if card["state"] == "UNCERTAIN":
                self.settling.add(name)
            self.driver.stop(name)
        else:
            self.driver.cancel(name)        # The turn's history died with the old controller.
            if self.driver.poll(name)["kind"] == "busy":
                self.turns[name] = SimpleNamespace(job=None, progress=None, moved_at=self.clock.now(),
                                                   cancel_at=self.clock.now(), hung=False)

    # -- Calls --

    def call(self, request):
        """Answer one request. Always returns a dictionary with `ok`."""
        try:
            with self.cond:
                return copy.deepcopy(self._call(request))
        except Refuse as refusal:
            return refusal.body

    def _call(self, request):
        need(isinstance(request, dict), "request")
        given = request.get("token")
        if not isinstance(given, str) or not hmac.compare_digest(given.encode("utf-8", "replace"), self.token.encode()):
            raise Refuse("unauthorized")
        now = self.clock.now()
        while self.calls and self.calls[0] <= now - 60:
            self.calls.popleft()
        if len(self.calls) >= CALLS_PER_MINUTE:
            raise Refuse("rate_limited", retry_after_s=60)
        self.calls.append(now)
        op, rid = request.get("op"), request.get("request_id")
        need(isinstance(op, str) and op in OPERATIONS, "op")
        need(isinstance(rid, str) and 1 <= len(rid) <= 128, "request_id")
        body = {k: v for k, v in request.items() if k != "token"}
        context = dict(id=rid, digest=digest(body))
        self._wait(lambda: rid not in self.inflight or self.inflight[rid] != context["digest"])
        if rid in self.inflight:
            raise Refuse("invalid", field="request_id", message="already used with another body")
        old = self.state["replies"].get(rid) or self.replies.get(rid)
        if old:
            need(old["digest"] == context["digest"], "request_id", "already used with another body")
            return old["body"]
        needs = {"op", "request_id"} | (set() if op in ("offer", "acquire") else {"lease", "epoch"})
        fields = {k: v for k, v in body.items() if k not in needs}
        self.inflight[rid] = context["digest"]
        try:
            self.tick()                     # Time first, so an expired lease is seen as expired.
            if "lease" in needs:
                self._lease(request, ended_ok=op in ("status", "result", "release"))
            answer = dict(OPERATIONS[op](self, fields, request, context), ok=True)
        except Refuse as refusal:
            answer = refusal.body
        except GitError as error:           # This request fails, the server goes on.
            say(f"{op}: {error}", file=sys.stderr)
            answer = dict(ok=False, error="repository_unavailable")
        finally:
            del self.inflight[rid]
            self.cond.notify_all()
        if rid not in self.state["replies"]:    # Changed nothing durable: memory is enough.
            self.replies[rid] = dict(digest=context["digest"], body=answer)
            while len(self.replies) > 4096:
                self.replies.popitem(last=False)
        return answer

    def _wait(self, ready, seconds=None):
        """Run ticks until ready() or the time is over. Waiting releases the lock."""
        end = None if seconds is None else self.clock.now() + seconds
        while not ready():
            left = POLL_S if end is None else end - self.clock.now()
            if left <= 0:
                return
            self.clock.wait(self.cond, min(left, POLL_S))
            self.tick()

    def _lease(self, request, ended_ok=False):
        """The caller's lease, after the epoch check. A valid call is a heartbeat."""
        lease = self.state["leases"].get(request.get("lease")) if isinstance(request.get("lease"), str) else None
        need(lease, "lease")
        need(whole(request.get("epoch"), 1, lease["epoch"]), "epoch")
        if request["epoch"] < lease["epoch"]:
            raise Refuse("stale_epoch")
        if lease["state"] == "ended" and not (ended_ok and self.clock.now() < lease["ended_at"] + KEEP_S):
            raise Refuse("lease_expired")
        self.last_call = self.clock.now()
        return lease

    def _live_lease(self):
        return self.state["leases"].get(self.state["lease"])

    def _job(self, name, field="job_id"):
        need(isinstance(name, str) and name in self.state["jobs"], field)
        return self.state["jobs"][name]

    # -- Offer and acquire --

    def _capacity(self, wants):
        """What the cards could give now. Reserves nothing."""
        lease, names, warm, reasons, actions = self._live_lease(), [], [], [], []
        for card in self.driver.cards():
            state = self.state["cards"].get(card["card"], dict(state="FREE"))
            if state["state"] == "UNCERTAIN":
                reasons.append("card_uncertain")
                actions.append("check_card")
            elif state.get("quarantine"):
                reasons.append("card_quarantined")
                actions.append("check_card")
            elif lease:                     # Only what this lease already holds
                if card["card"] in lease["cards"] and lease["state"] == "active" and self._usable(card["card"]):
                    names.append(card["card"])
                else:
                    reasons.append("card_not_available")
            elif state["state"] not in ("FREE", "WARM") or card["other"] and state["state"] == "FREE":
                reasons.append("card_reserved")
            elif card["speech"]:
                reasons.append("speech_active")
                actions.append("release_speech_card")
            else:
                (warm if state["state"] == "WARM" else names).append(card["card"])
        if not lease:                       # `names` holds the cards that need a cold start until the last line.
            spare = self.driver.ram_gib() - self.ram_gib
            most = 0 if spare < 0 else 1 + int(spare / ENGINE_GIB)
            if most < len(names):
                names = names[:most]
                reasons.append("ram")
            work = sum(w["count"] * ROLES[w["role"]].steps * STEP_S for w in wants)
            if names and len(warm + names) > 1 and work <= COLD_START_S:
                names = [] if warm else names[:1]   # Another cold start would cost more than it saves.
                reasons.append("second_card_no_gain")
            names = warm + names
        loads = {name: [j["spec"]["role"] for j in self._on_card(name)] for name in names}
        ready = 0 if any(self._card(n)["state"] in ("SERVING", "WARM") for n in names) else COLD_START_S
        roles = {}
        for want in wants:
            role, granted = want["role"], 0
            for _ in range(want["count"]):
                options = [n for n in names if fits(loads[n], role)]
                if not options:
                    reasons.append("card_full" if names else "no_card")
                    break
                best = min(options, key=lambda n: len(loads[n]))
                finish = ready + (len(loads[best]) + 1) * ROLES[role].steps * STEP_S
                if want.get("deadline_s") is not None and finish > want["deadline_s"]:
                    reasons.append("deadline")
                    break
                loads[best].append(role)
                granted += 1
            roles[role] = dict(granted=granted, context=ROLES[role].context, output_reserve=ROLES[role].reserve,
                               est_wait_s=round(max([0] + [len(x) - 1 for x in loads.values()]) * STEP_S, 1), ready_in_s=ready)
        used = [n for n in names if loads[n]]
        return used, dict(roles=roles, reduced=any(roles[w["role"]]["granted"] < w["count"] for w in wants),
                          reasons=sorted(set(reasons)), owner_actions=sorted(set(actions)))

    def _offer(self, wants, repo):
        cards, body = self._capacity(wants)
        name, now = "offer-" + secrets.token_hex(8), self.clock.now()
        self.offers = {k: v for k, v in self.offers.items() if v["until"] > now}
        self.offers[name] = dict(until=now + OFFER_S, wants=wants, repo=repo, body=body)
        return dict(offer_id=name, valid_s=OFFER_S, **body)

    def op_offer(self, fields, request, context):
        need(set(fields) == {"wants", "repo"}, "wants, repo", "exactly these fields")
        need(isinstance(fields["repo"], str) and fields["repo"] in self.repos, "repo", code="out_of_scope")
        wants = fields["wants"]
        need(isinstance(wants, list) and 1 <= len(wants) <= len(ROLES), "wants")
        for want in wants:
            need(isinstance(want, dict) and {"role", "count"} <= set(want) <= {"role", "count", "deadline_s"}, "wants")
            need(isinstance(want["role"], str) and want["role"] in ROLES and whole(want["count"], 1, 16), "wants")
            need(want.get("deadline_s") is None or whole(want["deadline_s"], 1, LEASE_S), "wants.deadline_s")
        need(len({w["role"] for w in wants}) == len(wants), "wants", "name each role once")
        return self._offer(wants, fields["repo"])

    def op_acquire(self, fields, request, context):
        need(set(fields) in ({"offer_id"}, {"resume"}), "offer_id", "exactly one of offer_id, resume")
        lease, now = self._live_lease(), self.clock.now()
        if "resume" in fields:
            old = self.state["leases"].get(fields["resume"]) if isinstance(fields["resume"], str) else None
            need(old, "resume")
            if old["state"] == "ended":
                raise Refuse("lease_expired")
            body = self._lease_body(old, epoch=old["epoch"] + 1)
            self.log("lease_set", (context, body), lease=old["lease"], set=dict(epoch=old["epoch"] + 1))
            self.last_call = now
            return body
        offer = self.offers.get(fields["offer_id"]) if isinstance(fields["offer_id"], str) else None
        if not offer or offer["until"] <= now:
            raise Refuse("offer_expired")
        if lease:
            raise Refuse("planner_active")
        cards, body = self._capacity(offer["wants"])
        granted = {r: v["granted"] for r, v in body["roles"].items()}
        if not cards and body["owner_actions"]:
            raise Refuse("needs_owner", owner_actions=body["owner_actions"])
        if not cards or any(granted[r] < v["granted"] for r, v in offer["body"]["roles"].items()):
            raise Refuse("capacity_changed", offer=self._offer(offer["wants"], offer["repo"]))
        name = "lease-" + secrets.token_hex(8)
        warm = any(self._card(n)["state"] == "WARM" for n in cards)
        body = dict(lease=name, epoch=1, state="ready" if warm else "starting", ready_in_s=0 if warm else COLD_START_S,
                    expires_at=now + self.lease_s, idle_s=IDLE_S)
        self.log("lease", (context, body), lease=name, cards=cards, expires_at=now + self.lease_s)
        self.last_call = self.idle_since = now
        self.tick()                         # Takes over warm engines and starts the others.
        return body

    def _lease_body(self, lease, epoch=None):
        ready = any(self.state["cards"].get(c, {}).get("state") == "SERVING" for c in lease["cards"])
        state = lease["state"] if lease["state"] != "active" else "ready" if ready else "starting"
        return dict(lease=lease["lease"], epoch=epoch or lease["epoch"], state=state,
                    ready_in_s=0 if ready else COLD_START_S, expires_at=lease["expires_at"], idle_s=IDLE_S)

    # -- Submit --

    def _needs(self, job):
        after = job["spec"]["base"]["after"] if isinstance(job["spec"]["base"], dict) else None
        return set(job["spec"]["depends_on"]) | ({after} if after else set())

    def op_submit(self, fields, request, context):
        jobs = self.state["jobs"]
        spec = normalise(fields, self.repos)
        mark = digest(spec)
        old = jobs.get(spec["job_id"])
        if old:
            if old["digest"] != mark:
                raise Refuse("duplicate_conflict", digests=[old["digest"], mark])
            return self._place_in_queue(old)
        if self._live_lease()["state"] != "active":
            raise Refuse("lease_expired")
        for name in spec["depends_on"]:
            self._job(name, "depends_on")
        if isinstance(spec["base"], dict):
            need(self._job(spec["base"]["after"], "base")["spec"]["repo"] == spec["repo"], "base", "another repository")
        elif not self.repos[spec["repo"]].has(spec["base"]):
            raise Refuse("unknown_base")
        before = self._job(spec["continues"], "continues") if spec["continues"] else None
        tokens = size(spec["task"], "task") // 4 + (before["context_used"] if before else 0)
        need(tokens <= ROLES[spec["role"]].context, "role", code="role_too_small")
        # Overlapping writers need an order: the new job must depend, directly or not, on the older one.
        ordered, todo = set(), [*spec["depends_on"], *([spec["base"]["after"]] if isinstance(spec["base"], dict) else [])]
        while todo:
            name = todo.pop()
            if name not in ordered:
                ordered.add(name)
                todo += self._needs(jobs[name])
        for job in jobs.values():
            if (job["state"] not in FINAL and job["id"] not in ordered and job["id"] != spec["continues"]
                    and job["spec"]["repo"] == spec["repo"] and overlap(job["spec"]["write_scope"], spec["write_scope"])):
                raise Refuse("scope_conflict", job_id=job["id"])
        if sum(j["state"] not in FINAL | DECIDABLE for j in jobs.values()) >= MAX_LIVE:
            raise Refuse("queue_full", retry_after_s=60)
        state = "waiting_dep" if ordered else "queued"
        ahead = sum(j["state"] == "queued" for j in jobs.values())
        body = dict(job_id=spec["job_id"], state=state, position=ahead, est_start_s=self._est_start(ahead))
        self.log("job", (context, body), spec=spec, digest=mark, state=state, lease=self.state["lease"])
        self.tick()
        return body

    def _est_start(self, ahead):
        ready = any(c["state"] == "SERVING" for c in self.state["cards"].values())
        return round((0 if ready else COLD_START_S) + ahead * ROLES["fix"].steps * STEP_S)

    def _place_in_queue(self, job):
        ahead = sum(j["state"] == "queued" and j["order"] < job["order"] for j in self.state["jobs"].values())
        return dict(job_id=job["id"], state=self._shown(job), position=ahead,
                    est_start_s=self._est_start(ahead) if job["state"] in WAITING else 0)

    # -- Status, result, cancel --

    def _shown(self, job):
        """The state a planner sees: running splits into running, waiting_turn and in_check."""
        run = self.runs.get(job["id"])
        if job["state"] != "running" or run is None:
            return job["state"]
        return dict(turn="running", check="in_check", ready="waiting_turn")[run.phase]

    def _seconds(self, job):
        run = self.runs.get(job["id"])
        return job["seconds_used"] if run is None else run.before_s + self.clock.now() - run.began

    def _pool(self, lease):
        body = self._lease_body(lease)
        events = [c["why"] for c in (self.state["cards"].get(n, {}) for n in lease["cards"]) if c.get("why") and c["state"] == "FAILED"]
        actions = ["check_card"] if any(c["state"] == "UNCERTAIN" for c in self.state["cards"].values()) else []
        if any(j["outcome"] == "conflict" and j["state"] == "held" for j in self.state["jobs"].values()):
            actions.append("check_integration_ref")
        return dict(body, reason=lease["reason"], handback=lease["handback"], reasons=events, owner_actions=actions)

    def op_status(self, fields, request, context):
        need(not set(fields) - {"job_ids", "since", "wait_s"}, "status")
        since, wait_s = fields.get("since"), fields.get("wait_s", 0)
        need(since is None or whole(since, 0, self.state["seq"]), "since")
        need(isinstance(wait_s, (int, float)) and not isinstance(wait_s, bool) and 0 <= wait_s <= 30, "wait_s")
        names = fields.get("job_ids")
        need(names is None or strings(names, 256), "job_ids")
        for name in names or []:
            self._job(name, "job_ids")
        lease = self._lease(request, ended_ok=True)

        def chosen():
            jobs = [self.state["jobs"][n] for n in names] if names is not None else [
                j for j in self.state["jobs"].values() if j["lease"] == lease["lease"] or j["state"] not in FINAL]
            return [j for j in jobs if since is None or j["changed"] > since]

        if since is not None:
            self._wait(lambda: chosen() or lease["changed"] > since, wait_s)
            self._lease(request, ended_ok=True)     # A planner replaced while it waited must not read on.
        report = {}
        for job in chosen():
            role = ROLES[job["spec"]["role"]]
            report[job["id"]] = dict(state=self._shown(job), attempt=job["attempt"], steps_used=job["steps_used"],
                                     tokens_used=job["tokens_used"], seconds_used=round(self._seconds(job), 1),
                                     context_left=role.context + role.reserve - job["context_used"],
                                     last_event=job["last_event"], reason=job["reason"])
        return dict(pool=self._pool(lease), jobs=report, cursor=self.state["seq"])

    def op_result(self, fields, request, context):
        need({"job_id"} <= set(fields) <= {"job_id", "include"}, "job_id")
        job = self._job(fields["job_id"])
        kinds = ("patch_text", "paths", "summary")
        include = fields.get("include", list(kinds))
        need(strings(include) and set(include) <= set(kinds), "include")
        lease = self.state["leases"][job["lease"]]
        if lease["ended_at"] is not None and self.clock.now() >= lease["ended_at"] + KEEP_S:
            raise Refuse("lease_expired")
        if job["state"] not in FINAL | DECIDABLE:
            raise Refuse("not_finished", state=self._shown(job))
        shown = {"paths", "summary"} & set(include) if self.disclosure == "D1" else set()
        patch = job["patch"] and {k: job["patch"][k] for k in ("ref", "sha256", "files", "added", "removed")}
        body = dict(job_id=job["id"], state=job["state"], attempt=job["attempt"], base=job["base"], patch=patch,
                    checks=job["checks"], scope_ok=job["scope_ok"], stopped_by=job["stopped_by"], reason=job["reason"],
                    outcome=job["outcome"], integrated_commit=job["integrated"],
                    questions=[dict(code=q, text=None) for q in job["questions"]],
                    usage=dict(steps=job["steps_used"], output_tokens=job["tokens_used"],
                               wall_s=round(job["seconds_used"], 1), queue_s=round(job["queue_s"], 1)),
                    profile_id=self.driver.profile_id, evidence_id="ev-" + digest([job["lease"], job["id"]])[:16],
                    withheld=[k for k in kinds if k not in shown])
        if "paths" in shown:
            body["paths"] = (job["patch"] or {}).get("paths", []) or job["outside"]
        if "summary" in shown:
            body["summary"] = dict(untrusted=True, text=job["summary"])
        return body

    def op_cancel(self, fields, request, context):
        need({"job_id"} <= set(fields) <= {"job_id", "keep_workspace"}, "job_id")
        keep = fields.get("keep_workspace", False)
        need(isinstance(keep, bool), "keep_workspace")
        job = self._job(fields["job_id"])
        run = self.runs.get(job["id"])
        if job["state"] in FINAL | DECIDABLE | {"cancelling"}:
            return dict(job_id=job["id"], state=job["state"])
        wait = job["state"] == "running" and run.phase == "turn"
        body = dict(job_id=job["id"], state="cancelling" if wait else "cancelled")
        if wait:
            self.job_set(job, (context, body), state="cancelling", keep=keep)
            self._cancel_turn(job["card"])
        else:
            self._cancelled(job, (context, body), keep)
        return body

    def _cancel_turn(self, card):
        self.driver.cancel(card)
        if self.turns[card].cancel_at is None:
            self.turns[card].cancel_at = self.clock.now()

    def _cancelled(self, job, reply=None, keep=None):
        self._end(job, "cancelled", reply, **({} if keep is None else dict(keep=keep)))
        folder, run = self._workspace(job), self.runs.pop(job["id"], None)
        if job["keep"] and run:
            try:
                partial = self.repos[job["spec"]["repo"]].collect(job["base"], folder, run.names)
                self._keep_file(job, "partial.diff", partial["patch"])
                self.job_set(job, partial=dict(sha256=hashlib.sha256(partial["patch"]).hexdigest(), files=partial["files"]))
            except (GitError, ValueError, OSError):
                pass                        # The folder itself is kept, so nothing is lost.
        elif not job["keep"]:
            shutil.rmtree(folder, ignore_errors=True)

    def _end(self, job, state, reply=None, **values):
        """Put a job in a final state and stop what it still has running."""
        self.job_set(job, reply, state=state, seconds_used=self._seconds(job), **values)
        for suite in [x for x in self.suites if x.job == job["id"] and x.purpose != "accept"]:
            self._drop_suite(suite)
        if state != "cancelled":
            self.runs.pop(job["id"], None)
            shutil.rmtree(self._workspace(job), ignore_errors=True)
        for card, turn in self.turns.items():
            if turn.job == job["id"]:       # The card stays busy until the engine confirms.
                turn.job = None
                self._cancel_turn(card)

    # -- Decide --

    def op_decide(self, fields, request, context):
        need({"job_id", "verdict"} <= set(fields) <= {"job_id", "verdict", "patch_sha256"}, "job_id, verdict, patch_sha256")
        verdict, sha = fields["verdict"], fields.get("patch_sha256")
        need(verdict in ("accept", "reject", "hold"), "verdict")
        self._wait(lambda: self.state["accept"] is None)        # One integration writer
        self._lease(request)                                    # Still the current planner after the wait?
        job = self._job(fields["job_id"])
        have = job["patch"]["sha256"] if job["patch"] else None
        if job["state"] in ("accepted", "rejected"):
            need(verdict == job["state"][:6], "verdict", f"already {job['state']}")
        elif job["state"] not in DECIDABLE or verdict == "accept" and not have:
            raise Refuse("not_finished", state=self._shown(job))
        if sha != have and (verdict == "accept" or sha is not None):
            raise Refuse("patch_mismatch")
        if job["state"] == "accepted":
            return self._verdict(job, "integrated", "accepted", job["integrated"])
        if job["state"] == "rejected":
            return self._verdict(job, None, "rejected")
        if verdict != "accept":
            state = dict(reject="rejected", hold="held")[verdict]
            body = self._verdict(job, None, state)
            self.job_set(job, (context, body), state=state)
            self.tick()                     # Dependents learn at once.
            return body
        repo = self.repos[job["spec"]["repo"]]
        self.log("accept_begin", job=job["id"], request=context, tip=self.state["repos"][job["spec"]["repo"]]["tip"],
                 patch_sha256=have)
        self._accept_start(job, repo)
        self._wait(lambda: context["id"] in self.state["replies"])
        self.tick()
        return self.state["replies"][context["id"]]["body"]

    def _verdict(self, job, outcome, state, commit=None):
        return dict(job_id=job["id"], state=state, outcome=outcome, integrated_commit=commit)

    def _accept_start(self, job, repo):
        """Build the candidate commit on the current tip and start its checks. Moves nothing."""
        tip = self.state["accept"]["tip"]
        try:
            if any(c["verdict"] != "pass" for c in job["checks"]):
                return self._accept_end("checks_failed")
            if repo.ref() != tip:           # Someone else moved our ref: never build on that.
                return self._accept_end("conflict")
            patch = (self._job_folder(job) / "patch.diff").read_bytes()
            if hashlib.sha256(patch).hexdigest() != job["patch"]["sha256"]:
                return self._accept_end("conflict")
            tree = repo.patched(tip, patch) if patch else repo.tree(tip)
            if tree is None:
                return self._accept_end("stale")
            if tree == repo.tree(tip):      # Nothing left to add, so the ref stays.
                return self._accept_end("integrated", tip)
            new = repo.commit(tree, tip, f"pool: accept {job['id']}\n\npatch {job['patch']['sha256']}\n", self.clock.now())
            self._add_suite("accept", job, new, new=new)
        except (GitError, OSError) as error:
            say(f"accept of {job['id']}: {error}", file=sys.stderr)
            self._accept_end("conflict")

    def _accept_checked(self, job, suite):
        """Checks passed on the candidate: journal the intent, swap the ref, journal the result."""
        repo, tip = self.repos[job["spec"]["repo"]], self.state["accept"]["tip"]
        if any(c["verdict"] != "pass" for c in suite.results):
            return self._accept_end("checks_failed", checks=suite.results)
        try:
            if repo.ref() != tip:
                return self._accept_end("conflict")
        except GitError as error:
            say(f"accept of {job['id']}: {error}", file=sys.stderr)
            return self._accept_end("conflict")
        self.log("accept_intent", job=job["id"], old=tip, new=suite.new)
        try:
            swapped = repo.swap(suite.new, tip)
        except GitError as error:           # It may have happened. `tick` looks until the ref can be read.
            say(f"accept of {job['id']}: {error}", file=sys.stderr)
            self.accept_due = self.clock.now()
            return
        if swapped:
            self._accept_end("integrated", suite.new, moved=True)
        else:
            self._accept_end("conflict")

    def _accept_resolve(self):
        """An accept that was cut short: compare the ref with what the intent recorded."""
        accept = self.state["accept"]
        ref = self.repos[self.state["jobs"][accept["job"]]["spec"]["repo"]].ref()
        self.accept_due = None
        if accept["new"] and ref == accept["new"]:
            self._accept_end("integrated", accept["new"], moved=True)
        else:
            self._accept_end("interrupted" if ref == accept["tip"] else "conflict")

    def _accept_end(self, outcome, commit=None, moved=False, checks=None):
        accept = self.state["accept"]
        job = self.state["jobs"][accept["job"]]
        state = "accepted" if commit else "held"
        self.log("accept_result", (accept["request"], self._verdict(job, outcome, state, commit)), job=job["id"],
                 state=state, outcome=outcome, commit=commit, moved=moved, tip=accept["tip"], base=job["base"], checks=checks)

    # -- Release --

    def op_release(self, fields, request, context):
        need(set(fields) == {"mode"} and fields["mode"] in ("drain", "now"), "mode")
        lease = self._lease(request, ended_ok=True)
        if lease["state"] == "ended":
            if not lease["handback"]["verified"]:
                raise Refuse("release_unverified", handback=lease["handback"])
            return dict(handback=lease["handback"])
        body = dict(handback=self._handback(lease, "releasing", False, []))
        if lease["state"] == "active":
            self.log("lease_set", (context, body), lease=lease["lease"],
                     set=dict(state="draining", mode=fields["mode"], reason="release"))
        elif fields["mode"] == "now" and lease["mode"] != "now":
            self.log("lease_set", (context, body), lease=lease["lease"], set=dict(mode="now"))
        self.tick()
        return body

    def _handback(self, lease, state, verified, conflicts):
        return dict(state=state, verified=verified, conflicts=conflicts, evidence_id="ev-" + digest(lease["lease"])[:16])

    # -- Time --

    def tick(self):
        """Do everything that is due now. Called by the server loop and by every waiting call."""
        with self.cond:
            now = self.clock.now()
            lease = self._live_lease()
            if lease:
                self._lease_time(lease, now)
                self._poll_cards(lease, now)
            self._tend(lease, now)
            self._resolve_waiting()
            if lease:
                self._place(lease, now)
            self._poll_turns(now)
            if lease:
                self._limits()
            self._poll_suites(now)
            if self.accept_due is not None and now >= self.accept_due:
                try:
                    self._accept_resolve()
                except GitError as error:
                    say(f"accept: {error}", file=sys.stderr)
                    self.accept_due = self.clock.now() + GIT_S
            if lease:
                self._dispatch(now)
                if lease["state"] == "draining":
                    self._drain(lease)

    def lost(self):
        """Row 11: no valid call for ten minutes."""
        return self.clock.now() - self.last_call >= LOST_S

    def _lease_time(self, lease, now):
        if lease["state"] == "active":
            jobs = self.state["jobs"].values()
            if self.state["accept"] or any(j["state"] in ("running", "cancelling", "verifying") for j in jobs) or (
                    not self.lost() and any(j["state"] in WAITING for j in jobs)):
                self.idle_since = now
            if now >= lease["expires_at"]:
                self.log("lease_set", lease=lease["lease"], set=dict(state="draining", mode="now", reason="hard_limit"))
            elif now - self.idle_since >= IDLE_S:
                self.log("lease_set", lease=lease["lease"], set=dict(state="draining", mode="drain", reason="idle"))
        elif lease["state"] == "draining" and lease["mode"] != "now" and now >= lease["expires_at"]:
            self.log("lease_set", lease=lease["lease"], set=dict(mode="now"))

    def _card(self, name):
        return self.state["cards"].get(name, dict(state="FREE", failed_at=[], retry=False))

    def _usable(self, name):
        card = self._card(name)
        if card.get("quarantine"):
            return False
        return card["state"] in ("FREE", "STARTING", "SERVING", "WARM") or card["state"] == "FAILED" and card["retry"]

    def _on_card(self, name):
        return [j for j in self.state["jobs"].values() if j["card"] == name and j["state"] in ("running", "cancelling")]

    def _poll_cards(self, lease, now):
        for name in lease["cards"]:
            card = self._card(name)
            if card["state"] == "FREE" and lease["state"] == "active" and not card.get("quarantine"):
                unit = f"pool-{name}-{self.state['seq'] + 1}-{secrets.token_hex(4)}"     # Never used before, by anyone
                self.log("card", card=name, state="STARTING", unit=unit, started=now)
                self.driver.start(name, unit)
            elif card["state"] == "WARM" and lease["state"] == "active":
                self.log("card", card=name, state="SERVING")
            elif card["state"] == "STARTING":
                ready = self.driver.ready(name)
                if ready:
                    self.log("card", card=name, state="SERVING")
                elif ready is False or now - card["since"] >= START_LIMIT_S:
                    self._card_failed(name, self.driver.trouble(name) or "start_failed", now)
            elif card["state"] in ("SERVING", "DRAINING") and (why := self.driver.trouble(name)):
                self._card_failed(name, why, now)
            elif card["state"] == "FAILED" and lease["state"] == "active":
                stopped = self.driver.stopped(name)
                if stopped is None:
                    self._uncertain(name, **self._last_words(name))
                elif stopped and card["retry"]:
                    self.log("card", card=name, state="FREE", **self._last_words(name))
            elif card["state"] == "RELEASING":
                self._releasing(name)

    def _releasing(self, name):
        stopped = self.driver.stopped(name)
        if stopped is None:
            self._uncertain(name, **self._last_words(name))
        elif stopped:
            self.log("card", card=name, state="FREE", **self._last_words(name))

    def _last_words(self, name):
        """The log is read once more when the engine has ended. A device error there closes the card like any other."""
        return dict(why="device_error", quarantine="device_error") if self.driver.trouble(name) == "device_error" else {}

    def _uncertain(self, name, why="release not verified", **more):
        """The facts disagree. This card gets no engine. A restart, or the controller's end, looks at it again:
        an engine that is then provably ours is stopped, and a card that is proven empty is free."""
        self.log("card", card=name, state="UNCERTAIN", why=why, **more)
        for job in self._on_card(name):
            if job["state"] == "running":
                self.job_set(job, card=None, last_event="card_uncertain")

    def _tend(self, lease, now):
        """Cards outside the lease: end warm engines that are due, wanted back or ill, and finish every stop."""
        speech = {c["card"] for c in self.driver.cards() if c["speech"]}
        for name, card in list(self.state["cards"].items()):
            if card["state"] == "UNCERTAIN" and name in self.settling and self.driver.stopped(name):
                self.log("card", card=name, state="FREE", **self._last_words(name))
                self.settling.discard(name)
            if lease and name in lease["cards"]:
                continue
            if card["state"] == "WARM":
                why = self.driver.trouble(name)
                if why:
                    self._card_failed(name, why, now)
                elif now >= card["until"] or not self.warm_s or name in speech:
                    self.log("card", card=name, state="DRAINING")
            elif card["state"] in ("DRAINING", "FAILED"):
                self.log("card", card=name, state="RELEASING")
                self.turns.pop(name, None)
                self.driver.stop(name)
            elif card["state"] == "RELEASING":
                self._releasing(name)

    def _quarantine(self, why):
        """The reason, if no engine may start on the card any more."""
        return why if why not in REFUSALS and not (self.restarts and why in RETRY) else None

    def _card_failed(self, name, why, now):
        """Rows 23 to 25: one restart in ten minutes. A request that crashes twice costs its job, not the card."""
        why = self.driver.diagnose(name, why) or why
        turn = self.turns.pop(name, None)
        job = self.state["jobs"].get(turn.job) if turn and turn.job else None
        run, poison = self.runs.get(job["id"]) if job else None, False
        if job and job["state"] == "running" and not run.stop:
            key = (job["attempt"], run.step)
            poison, run.crash_key = run.crash_key == key, key
        recent = [t for t in self._card(name)["failed_at"] if now - t < CRASH_WINDOW_S]
        lease = self._live_lease()
        retry = bool(lease) and name in lease["cards"] and lease["state"] == "active" and (poison or not recent)
        retry = bool(retry and self.restarts and why in RETRY)
        self.log("card", card=name, state="FAILED", why=why, retry=retry, failed_at=recent + [now], quarantine=self._quarantine(why))
        self.driver.stop(name)
        if poison:
            self._end(job, "failed", reason="engine_poison")
        elif job and job["state"] == "cancelling":
            self._cancelled(job)
        elif job and run.stop:
            self._finish(job, run.stop)
        elif job:
            run.phase, run.ready_at = "ready", now
        for other in self._on_card(name):
            self.job_set(other, last_event="engine_restart", card=name if retry else None)

    def _resolve_waiting(self):
        jobs = self.state["jobs"]
        for job in list(jobs.values()):
            if job["state"] == "waiting_dep":
                needs = [jobs[n] for n in self._needs(job)]
                if any(n["state"] in FINAL - {"accepted"} for n in needs):
                    self.job_set(job, state="failed", reason="dep_failed")
                elif all(n["state"] == "accepted" for n in needs):
                    self.job_set(job, state="queued", queued_at=self.clock.now())

    def _place(self, lease, now):
        """Give jobs a card, in order. The first job that does not fit blocks the rest, so none starves."""
        jobs = self.state["jobs"].values()
        todo = [j for j in jobs if j["state"] == "running" and j["card"] is None]
        if lease["state"] == "active":
            queued = sorted((j for j in jobs if j["state"] == "queued"), key=lambda j: (-j["spec"]["priority"], j["order"]))
            if not any(map(self._usable, lease["cards"])):
                for job in todo + queued:
                    self._end(job, "failed", reason="engine_failed")
                return
            todo += [] if self.lost() else queued
        elif todo and not any(self._card(n)["state"] == "SERVING" for n in lease["cards"]):
            for job in todo:
                self._end(job, "failed", reason="engine_failed")
            return
        for job in todo:
            if now + job["spec"]["budget"]["wall_s"] - job["seconds_used"] > lease["expires_at"] and job["state"] == "queued":
                if job["last_event"] != "lease_too_short":
                    self.job_set(job, last_event="lease_too_short")
                continue
            role = job["spec"]["role"]
            options = [n for n in lease["cards"] if self._card(n)["state"] == "SERVING"
                       and fits([j["spec"]["role"] for j in self._on_card(n)], role)]
            if not options:
                break
            before = self.state["jobs"].get(job["spec"]["continues"]) or {}
            card = before.get("last_card") if before.get("last_card") in options else min(options, key=lambda n: len(self._on_card(n)))
            if job["state"] == "running":
                self.job_set(job, card=card, last_card=card, last_event="moved")
            else:
                self._start(job, card, now)

    def _start(self, job, card, now):
        base = job["spec"]["base"]
        if isinstance(base, dict):
            base = self.state["jobs"][base["after"]]["integrated"]
        self.job_set(job, state="running", card=card, last_card=card, attempt=job["attempt"] + 1, base=base,
                     queue_s=job["queue_s"] + now - job["queued_at"])
        folder, spec = self._workspace(job), job["spec"]
        try:
            shutil.rmtree(folder, ignore_errors=True)
            names = self.repos[spec["repo"]].export(base, folder, spec["read_scope"] + spec["write_scope"])
        except (GitError, OSError) as error:
            say(f"export for {job['id']}: {error}", file=sys.stderr)
            self._end(job, "failed", reason="export_failed")
            return
        self.runs[job["id"]] = SimpleNamespace(
            phase="ready", ready_at=now, began=now, before_s=job["seconds_used"], names=names, step=0, bad=0, stop=None,
            calls=[], ids=[], answers={}, final=None, crash_key=None, messages=[dict(role="user", content=spec["task"])])

    # -- Turns --

    def _dispatch(self, now):
        """One request per engine. The longest wait goes first, and priority breaks ties."""
        for name in self._live_lease()["cards"]:
            if self._card(name)["state"] not in ("SERVING", "DRAINING") or name in self.turns:
                continue
            ready = [j for j in self._on_card(name) if j["id"] in self.runs and self.runs[j["id"]].phase == "ready"]
            if ready:
                job = min(ready, key=lambda j: (self.runs[j["id"]].ready_at, -j["spec"]["priority"], j["order"]))
                run = self.runs[job["id"]]
                run.phase = "turn"
                self.turns[name] = SimpleNamespace(job=job["id"], progress=None, moved_at=now, cancel_at=None, hung=False)
                self.driver.begin(name, dict(job=job["id"], attempt=job["attempt"], step=run.step, role=job["spec"]["role"],
                                             max_tokens=ROLES[job["spec"]["role"]].reserve, tools=list(TOOLS),
                                             write_scope=job["spec"]["write_scope"], checks=self._open_checks(job),
                                             messages=copy.deepcopy(run.messages)))

    def _open_checks(self, job):
        """The checks a worker may run and read. A private check is only for the controller's own verdict."""
        checks = self.repos[job["spec"]["repo"]].config["checks"]
        return sorted(name for name, check in checks.items() if not check.get("private"))

    def _poll_turns(self, now):
        for name, turn in list(self.turns.items()):
            reply = self.driver.poll(name)
            if reply["kind"] == "busy":
                if reply["progress"] != turn.progress:
                    turn.progress, turn.moved_at = reply["progress"], now
                if turn.cancel_at is None and now - turn.moved_at >= HANG_S:
                    turn.hung = True
                    self._cancel_turn(name)
                elif turn.cancel_at is not None and now - turn.cancel_at >= CANCEL_S:
                    self._card_failed(name, "engine_hang", now)
            elif reply["kind"] == "crash" or turn.hung:
                self._card_failed(name, "engine_hang" if turn.hung else self.driver.trouble(name) or "engine_crash", now)
            else:
                del self.turns[name]
                job = self.state["jobs"].get(turn.job)
                if job is None:             # The job ended first. The engine is now idle.
                    continue
                if job["state"] == "cancelling":
                    self._cancelled(job)
                elif reply["kind"] == "cancelled":
                    self._finish(job, self.runs[job["id"]].stop)
                else:
                    self._reply(job, reply)

    def _reply(self, job, reply):
        run = self.runs[job["id"]]
        run.step += 1
        self.job_set(job, steps_used=job["steps_used"] + 1, tokens_used=job["tokens_used"] + reply["output_tokens"],
                          seconds_used=self._seconds(job), last_event="turn",
                          context_used=reply["prompt_tokens"] + reply["output_tokens"])
        calls = reply.get("calls") or []
        if "malformed" in reply or not isinstance(calls, list) or not all(map(usable_call, calls)):
            run.bad += 1
            self._keep_file(job, f"bad-{job['attempt']}-{run.step}.json", json.dumps(reply)[:65536].encode())
            note = "error: " + reply.get("note", "the reply was not a usable tool call") + ". Nothing was done"
            if reply.get("message"):        # A real engine: its own words go back, and every call gets an answer.
                run.messages.append(reply["message"])
            run.messages += [dict(role="tool", tool_call_id=i, content=note) for i in reply.get("ids", [])] or [dict(role="user", content=note)]
            run.calls, run.ids, run.final = [], [], None
            if run.bad >= MAX_BAD:
                return self._finish(job, "format")
        else:
            run.bad, run.calls, run.final = 0, list(calls), reply if reply.get("final") else None
            run.ids = list(reply.get("ids", []))
            if reply.get("message"):
                run.messages.append(reply["message"])
        self._tools(job)

    def _tools(self, job):
        """Run the pending tool calls. A check hands over to _poll_suites, which comes back here."""
        run, scope = self.runs[job["id"]], job["spec"]["write_scope"]
        while run.calls:
            call = dict(run.calls.pop(0))
            tool = call.pop("tool")
            run.answers = dict(tool_call_id=run.ids.pop(0)) if run.ids else {}
            if tool == "run_check" and call["name"] in self._open_checks(job):
                run.phase = "check"
                self._add_suite("tool", job, None, names=[call["name"]])
                return
            try:
                if tool == "run_check":
                    raise ToolError(f"no such check: {call['name']}")
                text = TOOLS[tool][1](self._workspace(job), scope, **call)
            except ToolError as error:
                text = f"error: {error}"
            run.messages.append(dict(role="tool", **run.answers, content=text[:TOOL_CHARS]))
        role, budget = ROLES[job["spec"]["role"]], job["spec"]["budget"]
        if run.stop or run.final:
            self._finish(job, run.stop or "finished")
        elif job["steps_used"] >= budget["steps"]:
            self._finish(job, "steps")
        elif job["tokens_used"] >= budget["output_tokens"]:
            self._finish(job, "tokens")
        elif role.context + role.reserve - job["context_used"] < role.reserve:
            self._finish(job, "context")
        else:
            run.phase, run.ready_at = "ready", self.clock.now()

    def _limits(self):
        for name, run in list(self.runs.items()):
            job = self.state["jobs"][name]
            if job["state"] == "running" and not run.stop and self._seconds(job) >= job["spec"]["budget"]["wall_s"]:
                run.stop = "wall"
                if run.phase == "turn":
                    self._cancel_turn(job["card"])
                else:
                    for suite in [x for x in self.suites if x.job == name]:
                        self._drop_suite(suite)
                    self._finish(job, "wall")

    # -- Verification --

    def _finish(self, job, why):
        """The worker stopped, for whatever reason. Collect the patch and judge it by scope and checks alone."""
        run, folder = self.runs.pop(job["id"]), self._workspace(job)
        seconds, final = run.before_s + self.clock.now() - run.began, run.final or {}
        question = final.get("question")
        notes = dict(stopped_by=why, seconds_used=seconds, card=None, summary=str(final.get("summary") or "")[:2048],
                     questions=[question if question in QUESTIONS else "other"] if question else [])
        try:
            got = self.repos[job["spec"]["repo"]].collect(job["base"], folder, run.names)
            outside = [p for p in got["paths"] if not in_scope(p, job["spec"]["write_scope"])]
            if outside or got["unsafe"]:
                self.job_set(job, state="failed", reason="outside_scope" if outside else "unsafe_file", scope_ok=False,
                             outside=(outside or got["unsafe"])[:100], **notes)
            else:
                sha = hashlib.sha256(got["patch"]).hexdigest()
                self._keep_file(job, "patch.diff", got["patch"])
                patch = {k: got[k] for k in ("files", "added", "removed", "paths")}
                self.job_set(job, state="verifying", scope_ok=True, tree=got["tree"],
                             patch=dict(patch, ref="patch-" + sha[:16], sha256=sha), **notes)
        except (GitError, ValueError, OSError) as error:
            say(f"collect for {job['id']}: {error}", file=sys.stderr)
            late = isinstance(error, GitTimeout)
            self.job_set(job, state="failed", reason="repository_unavailable" if late else "unsafe_file", scope_ok=None if late else False, **notes)
        shutil.rmtree(folder, ignore_errors=True)
        if job["state"] == "verifying":
            self._verify(job)

    def _verify(self, job):
        if job["spec"]["checks"]:
            self._add_suite("verify", job, job["tree"])
        else:
            self.job_set(job, state="done")

    def _add_suite(self, purpose, job, treeish, names=None, new=None):
        """Queue checks on a fresh copy: of a tree, or of the workspace for the worker's own run_check."""
        folder = self._job_folder(job) / purpose
        shutil.rmtree(folder, ignore_errors=True)
        suite = SimpleNamespace(purpose=purpose, job=job["id"], folder=folder, names=list(names or job["spec"]["checks"]),
                                results=[], output=[], handle=None, began=0, used=0, new=new)
        self.suites.append(suite)
        try:
            if treeish is None:
                shutil.copytree(self._workspace(job), folder, symlinks=True)
            else:
                self.repos[job["spec"]["repo"]].export(treeish, folder)
                for item in job["spec"]["extra_tests"]:
                    at = tool_path(folder, item["path"])
                    at.parent.mkdir(parents=True, exist_ok=True)
                    at.write_text(item["content"])
        except (GitError, OSError, ValueError, ToolError) as error:
            suite.results = [self._check_row(job, n, dict(ok=False, ran=0)) for n in suite.names]
            suite.names, suite.output = [], [f"no copy to check: {error}"]

    def _check_row(self, job, name, result):
        """One verdict. Fewer tests than the owner expects is a failure, whatever the exit status says."""
        expected = self.repos[job["spec"]["repo"]].config["checks"][name].get("expected", 1)
        verdict = "pass" if result["ok"] and result["ran"] >= expected else "fail"
        return dict(name=name, verdict=verdict, run_by="controller", ran=result["ran"], expected=expected)

    def _poll_suites(self, now):
        for suite in self.suites[:MAX_CHECKS]:
            job = self.state["jobs"][suite.job]
            checks, limit = self.repos[job["spec"]["repo"]].config["checks"], job["spec"]["budget"]["check_s"]
            while suite.names:
                if suite.handle is None and suite.used < limit:
                    suite.handle, suite.began = self.checks.start(checks[suite.names[0]], suite.folder), now
                result = self.checks.poll(suite.handle) if suite.handle else dict(ok=False, ran=0, output="", stopped="time")
                if result is None and suite.used + now - suite.began >= limit:
                    self.checks.stop(suite.handle)
                    result = dict(ok=False, ran=0, output="", stopped="time")
                if result is None:
                    break
                suite.used, suite.handle = suite.used + now - suite.began, None
                name = suite.names.pop(0)
                suite.results.append(self._check_row(job, name, result))
                suite.output.append(f"[{name}] {result['stopped'] or ''}\n{result['output'][-16384:]}")
            if not suite.names:
                self._drop_suite(suite)
                self._suite_done(job, suite)

    def _drop_suite(self, suite):
        if suite.handle:
            self.checks.stop(suite.handle)
        self.suites.remove(suite)
        shutil.rmtree(suite.folder, ignore_errors=True)

    def _suite_done(self, job, suite):
        text = "\n".join(suite.output)
        if suite.purpose == "tool":
            row = suite.results[0]
            run = self.runs[job["id"]]
            run.messages.append(dict(role="tool", **run.answers, content=f"{row['verdict']}: {text}"[:TOOL_CHARS]))
            self._tools(job)
            return
        self._keep_file(job, f"{suite.purpose}-output.txt", text.encode("utf-8", "replace"))
        if suite.purpose == "verify":
            self.job_set(job, state="done", checks=suite.results)
        else:
            self._accept_checked(job, suite)

    # -- Drain --

    def _drain(self, lease):
        """End what may not go on, then give the cards back. Repeats until every card is accounted for."""
        word = "cancelled" if lease["reason"] == "release" else "expired"
        for job in list(self.state["jobs"].values()):
            now = lease["mode"] == "now"
            if job["state"] in WAITING or now and (job["state"] == "running" or job["state"] == "verifying" and word == "cancelled"):
                self._cancelled(job) if word == "cancelled" else self._end(job, word)
            elif now and job["state"] == "cancelling":
                self._cancelled(job)
        for name in lease["cards"]:
            state = self._card(name)["state"]
            if state == "SERVING" and self._keep_warm(lease, name):
                if not self._on_card(name) and name not in self.turns:
                    self.log("card", card=name, state="WARM", until=self.clock.now() + self.warm_s)
            elif state in ("STARTING", "SERVING"):
                self.log("card", card=name, state="DRAINING")
            elif state == "FAILED" or state == "DRAINING" and not self._on_card(name):
                self.log("card", card=name, state="RELEASING")
                self.turns.pop(name, None)
                self.driver.stop(name)
        states = [self._card(name)["state"] for name in lease["cards"]]
        if all(state in ("FREE", "WARM", "UNCERTAIN") for state in states):
            clean = "UNCERTAIN" not in states       # "warm": our engine still holds a card, for warm_s at most.
            self.log("lease_set", lease=lease["lease"], set=dict(state="ended", handback=self._handback(
                lease, "unverified" if not clean else "warm" if "WARM" in states else "released", clean,
                [] if clean else ["engine_ownership_unclear"])))

    def _keep_warm(self, lease, name):
        """After a planner's release only. The engine must outlive the warm time and one more full lease."""
        card = self._card(name)
        return (self.warm_s > 0 and lease["reason"] == "release"
                and self.clock.now() + self.warm_s + self.lease_s <= card.get("started", 0) + self.driver.life_s)

    # -- Files --

    def _job_folder(self, job):
        return self.folder / "jobs" / job["id"]

    def _workspace(self, job):
        return self._job_folder(job) / f"workspace-{job['attempt']}"

    def _keep_file(self, job, name, data):
        """Evidence, on disk before the record that mentions it."""
        folder = self._job_folder(job)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / (name + ".new"), "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(folder / (name + ".new"), folder / name)
        for at in (folder, folder.parent):
            fd = os.open(at, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)


OPERATIONS = {name: getattr(Controller, "op_" + name)
              for name in ("offer", "acquire", "submit", "status", "cancel", "result", "decide", "release")}


# ---- Folder, token, socket ----

def private_folder(path):
    """Create the controller's folder with mode 0700, or accept one an earlier controller made."""
    path = outside_git(path)
    if not path.exists():
        path.mkdir(mode=0o700)
        path.chmod(0o700)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError(f"{path} must be a folder of this user with mode 0700")
    if any(path.iterdir()) and not (path / "journal.jsonl").exists():
        raise ValueError(f"{path} is not empty and holds no journal. Choose a new directory.")
    return path


def load_token(path):
    if not path.exists():
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "w") as f:
            f.write(secrets.token_hex(32))
            f.flush()
            os.fsync(f.fileno())
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise ValueError(f"{path} must have mode 0600")
    token = path.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError(f"{path} does not hold a token. Remove it to get a new one.")
    return token


def say(*text, file=None):
    """print for a process that must finish its work even if the terminal or the pipe is gone."""
    file = file or sys.stdout
    try:
        print(*text, file=file, flush=True)
    except (OSError, ValueError):
        with contextlib.suppress(OSError, ValueError):      # Or the flush at exit fails too and takes the exit code.
            os.dup2(os.open(os.devnull, os.O_WRONLY), file.fileno())


def socket_place(folder):
    """Where the socket of this controller folder lies. An address has 107 bytes at most, so it is not in a deep
    folder but in the user's private runtime folder. FOLDER/socket is a link to it. Creates nothing."""
    path, runtime = Path(folder).resolve() / "socket", os.environ.get("XDG_RUNTIME_DIR")
    if runtime and os.path.isdir(runtime):
        info = os.stat(runtime)
        if info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700:
            path = Path(runtime, "pool-control", digest(str(path))[:16])
    if len(os.fsencode(path)) > 107:
        raise ValueError(f"{path} is too long for a Unix socket: {len(os.fsencode(path))} bytes, 107 are possible. "
                         "Set XDG_RUNTIME_DIR to your private runtime folder, or choose a shorter one")
    return path


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """The only listener: a Unix socket with mode 0600 inside a 0700 folder. One JSON line each way."""
    daemon_threads = True
    block_on_close = False

    def __init__(self, controller):
        self.controller = controller
        link, self.path = controller.folder / "socket", socket_place(controller.folder)
        if self.path != link:
            self.path.parent.mkdir(mode=0o700, exist_ok=True)
        for old in (link, self.path):       # We hold the journal lock, so any old socket is dead.
            old.unlink(missing_ok=True)
        super().__init__(str(self.path), Handler)
        self.path.chmod(0o600)
        if self.path != link:
            link.symlink_to(self.path)

    def server_close(self):
        super().server_close()
        self.path.unlink(missing_ok=True)

    def handle_error(self, request, address):
        if not isinstance(sys.exception(), OSError):
            super().handle_error(request, address)


class Handler(socketserver.StreamRequestHandler):
    timeout = 120

    def handle(self):
        while line := self.rfile.readline(LINE_BYTES + 1):
            if len(line) > LINE_BYTES or not line.endswith(b"\n"):
                answer = dict(ok=False, error="invalid", field="size")
            else:
                try:
                    answer = self.server.controller.call(json.loads(line))
                except (ValueError, RecursionError):
                    answer = dict(ok=False, error="invalid", field="request")
            self.wfile.write(json.dumps(answer).encode() + b"\n")
            if answer.get("field") == "size":
                return


def ask(folder, op, fields, timeout=150, between=None):
    """Send one request as a local client. Reads the token from the controller's folder. Never waits longer than
    `timeout` seconds, and calls `between` twice a second, which may raise to give up."""
    folder, end, line = Path(folder), time.monotonic() + timeout, b""
    request = dict(dict(request_id=secrets.token_hex(16)), **fields, op=op, token=load_token(folder / "token"))
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(5)
        s.connect(os.path.realpath(folder / "socket"))
        s.sendall(json.dumps(request).encode() + b"\n")
        s.settimeout(.5)
        while not line.endswith(b"\n"):
            if between:
                between()
            if time.monotonic() > end:
                raise TimeoutError(f"no answer to {op} in {timeout} s")
            try:
                piece = s.recv(1 << 16)
            except TimeoutError:
                continue
            if not piece:
                raise ConnectionError("the controller closed the connection")
            line += piece
    return json.loads(line)


@contextlib.contextmanager
def abandoned(folder):
    """True while we hold the journal lock of a folder that has a journal and no living controller."""
    with contextlib.ExitStack() as stack:
        try:
            fcntl.flock(stack.enter_context(open(Path(folder) / "journal.jsonl", "rb")), fcntl.LOCK_EX | fcntl.LOCK_NB)
            ours = True
        except (FileNotFoundError, BlockingIOError):
            ours = False
        yield ours


def recall(folder, engine, host=None):
    """The last resort when no controller is left: stop the engines that its records prove to be ours.
    Returns {card: {proven, found}} for every card."""
    with abandoned(folder) as ours:
        if not ours:
            raise ValueError(f"{folder} has a living controller, or never had one. End the controller instead")
        driver = QueuedDriver(engine, Path(folder).resolve() / "engines", host, watch_s=3600)
        try:
            driver.shutdown()
            return driver.report()
        finally:
            driver.close()


def ending_signals():
    """Ctrl-C, a request to end, and a closed terminal, unless `nohup` made us deaf to that."""
    return [n for n in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP) if n != signal.SIGHUP or signal.getsignal(n) != signal.SIG_IGN]


def serve(folder, script, real=False, clear_quarantine=False):
    """Run until a signal. Every way out, planned or not, stops the engines that are provably ours."""
    ending, began, left, code = threading.Event(), None, {}, 1
    for number in ending_signals():         # First: adoption alone can take half a minute.
        signal.signal(number, lambda *_: ending.set())
    clock, driver, controller, checks, more = Clock(), None, None, None, {}
    socket_place(folder)
    try:
        if real:
            ram = script.get("ram_gib", RAM_START_GIB)
            checks = SandboxChecks()
            outside_git(folder)
            driver = QueuedDriver(script["engine"], Path(folder).resolve() / "engines", ram_gib=ram)
            more = dict(warm_s=script.get("warm_s", 600), ram_gib=ram, lease_s=script.get("lease_s"),
                        restarts=script.get("restarts", 0), clear_quarantine=clear_quarantine)
        controller = Controller(folder, script["repos"], driver or FakeDriver(script, clock), checks, clock,
                                script.get("disclosure", "D0"), **more)
        with Server(controller) as server:
            threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
            say(json.dumps(dict(ready=True, dir=str(controller.folder), driver="queued" if real else "fake")))
            while not controller.failed():
                if ending.is_set():
                    began = began or time.monotonic()
                    if controller.retire():
                        code = 0
                        break
                    if time.monotonic() - began > ENDING_S:
                        say("the orderly end takes too long, stopping the engines now", file=sys.stderr)
                        break
                controller.tick()
                time.sleep(POLL_S)
            else:
                say("the journal cannot be written, stopping", file=sys.stderr)
    except Exception:
        if controller is None:
            raise                           # `main` says why it cannot start.
        say(traceback.format_exc(), file=sys.stderr)
    finally:
        if driver:
            if controller:                  # We still hold its lock.
                left = driver.shutdown()
            else:
                with abandoned(folder) as ours:
                    left = driver.shutdown() if ours else {}
        if controller:
            left = {**{n: False for n, c in controller.state["cards"].items() if c["state"] == "UNCERTAIN"}, **left}
            controller.close()
        if driver:
            driver.close()
        doubt = sorted(card for card, empty in left.items() if not empty)
        if controller or left:
            say(json.dumps(dict(ended=True, uncertain=doubt)))
    return 1 if doubt else code


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = cli.add_subparsers(dest="action", required=True)
    run = actions.add_parser("serve", help="Run the controller until Ctrl-C")
    run.add_argument("--dir", type=Path, required=True, help="New folder outside any Git tree, or an earlier controller's")
    how = run.add_mutually_exclusive_group(required=True)
    how.add_argument("--fake", type=Path, help="JSON script for the fake engines and the repositories")
    how.add_argument("--config", type=Path, help="JSON file for real engines on the GPU. See the text above")
    run.add_argument("--clear-quarantine", action="store_true", help="Allow engines again on cards that a failure closed")
    end = actions.add_parser("stop", help="Without a controller: stop the engines that DIR proves to be ours. "
                         "Exit code 0 only if every card of CONFIG is proven empty, 1 if not, 2 if nothing was tried")
    end.add_argument("--dir", type=Path, required=True)
    end.add_argument("--config", type=Path, required=True)
    one = actions.add_parser("call", help="Send one operation and print the reply")
    one.add_argument("dir", type=Path)
    one.add_argument("operation", choices=sorted(OPERATIONS))
    one.add_argument("fields", nargs="?", default="{}", help="JSON object")
    args = cli.parse_args(argv)
    if args.action == "serve":
        try:
            return serve(args.dir, json.loads((args.fake or args.config).read_text()), bool(args.config), args.clear_quarantine)
        except (ValueError, KeyError, OSError, GitError) as error:
            cli.error(f"cannot start: {error}")
    if args.action == "stop":
        try:
            left = recall(args.dir, json.loads(args.config.read_text())["engine"])
        except (ValueError, KeyError, OSError) as error:
            cli.error(str(error))
        for card, row in left.items():
            say(f"{card}: {row['found']}")
        return 0 if left and all(row["proven"] for row in left.values()) else 1
    try:
        fields = json.loads(args.fields)
        if not isinstance(fields, dict):
            raise ValueError("the fields must be a JSON object")
        answer = ask(args.dir, args.operation, fields)
    except (ValueError, OSError) as error:
        cli.error(str(error))
    print(json.dumps(answer, indent=1))
    return 0 if answer["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
