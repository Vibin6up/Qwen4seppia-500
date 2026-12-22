"""GPU rehearsal of the workforce controller: start on demand, warm pool, release and four failures.

WARNING. Without --check this starts engines on the named cards. It refuses cards that anyone else holds.

It plays the planner. The controller is a process of its own (`pool.py serve`), asked over its socket, so it can be
killed like a real one. Jobs are small tasks of agentload with their hidden tests. Phases, each with a new controller:

  cold       CYCLES times: offer, acquire (cold start), one job per card, result, decide, release, card proven free
  warm       the same jobs, but the engine stays loaded between the leases
  kill       the engine unit is killed in the middle of a job. The job must end on a second engine, first attempt
  cancel     a job is cancelled in mid-stream. The next job must run on the same engine
  lease      this script holds the lease locks. The controller must offer nothing and start nothing
  restart    the controller is killed (-9) in the middle of a job. The next one must adopt the running engine

  python3 pool_rehearsal.py --config HOST.json --cards card0 --out DIR            new DIR outside any Git tree
  python3 pool_rehearsal.py --config HOST.json --cards card0,card1 --out DIR2     both cards, one job per card at a time
  python3 pool_rehearsal.py --config HOST.json --cards card0,card1 --check        reads state and changes nothing

HOST.json is the `engine` part of the controller's configuration, see QueuedDriver in pool.py. DIR/steps.jsonl gets
one line per step. Any stop rule ends the run and starts nothing more: 85 C, less than 4 GiB of available RAM, used
swap up by 1 GiB after loading, a device error or lack of memory in the engine log, an engine that dies unasked, two
failed health checks, a card or process that is not ours, or --ceiling. Ctrl-C and a closed terminal do the same.
The cards are then given back, by this script itself if the controller cannot, and checked by this script. A second
Ctrl-C shortens the wait for the controller. Engines carry a systemd limit of one hour, in case this script is killed.

Between two cycles of `cold` nothing holds the lease, so another program can take the card. We then refuse, and the
phase fails. The order is fixed: cold before warm. "Cold" is a new process: the model files are probably in the page
cache. Exit code: 0 all passed, 2 bad arguments, 3 refused or a phase failed, 4 cards not proven free.
"""
import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import agentload
import pool

PHASES = ("cold", "warm", "kill", "cancel", "lease", "restart")
ENDS = pool.FINAL | pool.DECIDABLE
LIFE_S, LEASE_S, WARM_S = 3600, 1500, 120       # An engine stays warm only while its life covers the other two.
DISK_GIB = 25
MEANING = dict(cold_start_s="new process, files probably in the page cache: from systemd-run to the first good health check",
               acquired_new_process="acquire until every card is ready, with a cold start. This is what a planner waits",
               acquired_warm_engine="the same with a warm engine. The difference is the gain of the warm pool",
               first_token_s="submit to first token. The warm-up has already cached the system prompt",
               order="fixed: cold before warm", reserved="the cards are not reserved between two cold cycles")


class Halt(Exception):
    """A stop rule, an interrupt, or a step that did not do what it must."""


def need(ok, why):
    if not ok:
        raise Halt(why)


def tasks(seed, count):
    """The `count` smallest implement and fix tasks, always the same for a seed. No two are equal."""
    found, bank = [], seed
    while len(found) < count:
        found += sorted((t for t in agentload.bank(bank) if t.kind in ("implement", "fix")), key=lambda t: (t.level, t.id))
        bank += 1
    return found[:count]


def rows(path):
    """Whole lines only: another process may be writing the last one."""
    try:
        return [json.loads(line) for line in path.read_text().splitlines(True) if line.endswith("\n")]
    except FileNotFoundError:
        return []


class Rehearsal:
    SHUT_S, CALL_S = pool.ENDING_S + 60, 90

    def __init__(self, engine, out, cycles, seed, host=None, serve=None, every=2.0, ceiling_s=5400):
        self.deadline, self.signals = time.monotonic() + ceiling_s, 0
        engine = dict(engine, life_s=min(LIFE_S, engine.get("life_s", LIFE_S)))
        self.engine, self.out, self.cycles, self.host, self.every = engine, out, cycles, host or pool.Host(), every
        self.serve = serve or [sys.executable, "-B", str(Path(pool.__file__).resolve()), "serve"]
        self.cards = engine["cards"]
        self.tasks = tasks(seed, cycles * len(self.cards))
        self.halt, self.expected, self.lock = None, set(), threading.Lock()
        self.controller, self.dir, self.held, self.phase, self.repos = None, None, {}, None, {}
        self.done = threading.Event()

    def note(self, step, **values):
        """Never raises: a full disk or a closed terminal must not keep us from giving the cards back."""
        row = dict(t=round(time.time(), 3), phase=self.phase, step=step, **values)
        try:
            with self.lock, open(self.out / "steps.jsonl", "a") as f:
                print(json.dumps(row, default=str), file=f, flush=True)
        except OSError as error:
            self.halt = self.halt or f"records cannot be written: {error!r}"
        pool.say(time.strftime("%H:%M:%S"), self.phase, step, json.dumps(values, default=str)[:300])

    # -- Stop rules, watched apart from the controller's own --

    def watch(self):
        misses = 0
        while not self.done.wait(self.every) and not self.halt:
            try:
                why, misses = self.ill(), 0
            except pool.HOST_ERRORS as error:
                misses += 1
                why = misses >= 2 and f"facts unreadable: {error!r}"
            except Exception as error:      # Without this thread there are no stop rules.
                why = f"watcher: {error!r}"
            if time.monotonic() > self.deadline:
                why = why or "ceiling: the time is up"
            if why:
                self.halt = why
                self.note("stop_rule", why=why)

    def ill(self):
        ram = self.host.ram_gib()
        if ram < pool.QueuedDriver.MIN_RAM_GIB:
            return f"ram: {ram:.1f} GiB available"
        for card in self.cards:
            gpu = self.host.gpu(card["uuid"])
            if any(gpu[k] != card[k] for k in ("uuid", "index", "bus", "watts")):
                return f"{card['card']}: identity changed"
            if gpu["heat"] >= pool.QueuedDriver.MAX_HEAT:
                return f"{card['card']}: {gpu['heat']} C"
            units = [r["unit"] for r in self.records() if r["card"] == card["card"]]
            for pid in gpu["pids"]:
                try:
                    ours = any(self.host.in_unit(pid, u) for u in units)
                except FileNotFoundError:
                    continue                # It ended between the two looks.
                if not ours:
                    return f"{card['card']}: process {pid} is not ours"
        return self.trouble()

    def trouble(self):
        """What the controller found wrong in this phase, or None."""
        with self.lock:                     # `open` changes both together.
            folder, expected = self.dir, set(self.expected)
        bad = [r["why"] for r in rows(folder / "engines/trouble.jsonl") if r["why"] not in expected] if folder else []
        return f"controller: {bad[0]}" if bad else None

    def records(self):
        """The controller's record of every unit it started, oldest first."""
        found = []
        for path in (self.dir / "engines").glob("pool-*.json") if self.dir else []:
            try:
                found.append(json.loads(path.read_text()))
            except FileNotFoundError:
                pass
        return sorted(found, key=lambda r: r["launched_at"])

    def pause(self, seconds=.2):
        if self.halt:
            raise Halt(self.halt)
        need(self.controller is None or self.controller.poll() is None, "the controller ended")
        time.sleep(seconds)

    def until(self, ready, what, limit):
        end = time.monotonic() + limit
        while not (value := ready()):
            need(time.monotonic() < end, f"timeout after {limit} s: {what}")
            self.pause()
        return value

    # -- Controller process --

    def open(self, name, warm_s=0, expected=()):
        """A new controller folder with one small repository per job, then the controller. `expected`: the trouble
        that this phase makes itself. Only then may an engine start again after a crash."""
        top = self.out / name
        top.mkdir()
        with self.lock:
            self.held, self.dir, self.expected = {}, top / "controller", set(expected)
        config = dict(engine=self.engine, warm_s=warm_s, lease_s=LEASE_S, ram_gib=pool.RAM_START_GIB, restarts=int(bool(expected)), repos={})
        for n, task in enumerate(self.tasks):
            source, hidden = top / f"source-{n}", top / f"hidden-{n}"
            agentload.write_tree(source, task.files)
            agentload.write_tree(hidden, task.hidden)
            for command in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", task.id]):
                subprocess.run(["git", "-c", "user.name=rehearsal", "-c", "user.email=rehearsal@localhost", *command], cwd=source, check=True, timeout=60,
                               env=dict(os.environ, GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1"))
            count = len(re.findall(r"^    def test_", task.hidden["hidden_checks.py"], re.M))
            config["repos"][f"job-{n}"] = dict(path=str(source), branch="main", checks=dict(
                visible=dict(suite="visible"), hidden=dict(suite=str(hidden), private=True, expected=count)))
            self.repos[n] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True, timeout=60).strip()
        (top / "config.json").write_text(json.dumps(config, indent=1))
        self.note("if_this_script_is_killed", run=f"python3 -B {pool.__file__} stop --dir {self.dir} --config {top / 'config.json'}")
        self.launch()

    def launch(self):
        top = self.dir.parent
        with open(top / "controller.log", "a") as log:      # Its own session: Ctrl-C reaches this script only.
            self.controller = subprocess.Popen([*self.serve, "--dir", str(self.dir), "--config", str(top / "config.json")],
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        start = time.monotonic()
        self.until(self.answers, "the controller", 60)
        self.note("controller_up", pid=self.controller.pid, seconds=round(time.monotonic() - start, 2))

    def answers(self):
        try:
            return pool.ask(self.dir, "status", {}, timeout=5).get("error") == "invalid"       # No lease yet is an answer too.
        except (OSError, ValueError):
            return False

    def shut(self):
        """Have the controller give the cards back and end. If it cannot, stop our engines ourselves, by its records."""
        child, self.controller = self.controller, None
        if not child:
            return
        if child.poll() is None:
            child.terminate()
        end = time.monotonic() + self.SHUT_S
        while child.poll() is None and time.monotonic() < end and self.signals < 2:
            time.sleep(.1)
        code = child.poll()
        self.note("controller_ended", code=code)
        if code == 0:
            return
        self.halt = self.halt or f"the controller did not end in order: {code}"
        if code is None:
            child.kill()                    # Our own child. Its engines have units of their own.
            child.wait(30)
        self.note("last_resort", cards=pool.recall(self.dir, self.engine, self.host))

    def free(self):
        """This script's own proof, by the machine's facts: {card: True, or what is still there}."""
        found = {}
        for card in self.cards:
            try:
                gpu = self.host.gpu(card["uuid"])
                left = dict(pids=gpu["pids"], used_mib=gpu["used"] if gpu["used"] >= pool.QueuedDriver.IDLE_MIB else 0,
                            lease=self.host.holders(card["lease"]), port=self.host.listening(card["port"]),
                            units=[r["unit"] for r in self.records() if self.host.unit(r["unit"])["alive"]])
                found[card["card"]] = {k: v for k, v in left.items() if v} or True
            except pool.HOST_ERRORS as error:
                found[card["card"]] = repr(error)
        return found

    def call(self, op, **fields):
        """One request. A stop rule or Ctrl-C ends the wait for an answer too."""
        return pool.ask(self.dir, op, fields, self.CALL_S, lambda: self.pause(0))

    def ask(self, op, **fields):
        self.pause(0)
        answer = self.call(op, **{**self.held, **fields})
        need(answer["ok"], f"{op}: {answer}")
        return answer

    # -- The six steps --

    def acquire(self):
        """Offer and acquire. Then wait until every card has an engine in service."""
        want, start = [dict(role="fix", count=1 if len(self.cards) == 1 else 3 * len(self.cards))], time.monotonic()
        before = {r["unit"] for r in self.records()}

        def offer():                        # The controller looks at the cards every two seconds.
            found = self.call("offer", wants=want, repo="job-0")
            need(found["ok"], f"offer: {found}")
            return found["roles"]["fix"]["granted"] == want[0]["count"] and found
        found = self.until(offer, "an offer for all cards", 30)
        self.note("offer", seconds=round(time.monotonic() - start, 3), ready_in_s=found["roles"]["fix"]["ready_in_s"], reasons=found["reasons"])
        start = time.time()
        lease = self.ask("acquire", offer_id=found["offer_id"])
        self.held = dict(lease=lease["lease"], epoch=lease["epoch"])
        engines = self.until(lambda: [r for r in self.records() if r["phase"] == "ready" and not r["released"]][-len(self.cards):] if
                             sum(r["phase"] == "ready" and not r["released"] for r in self.records()) >= len(self.cards) else None, "ready engines", 330)
        for r in engines:
            cold = r["unit"] not in before
            self.note("acquired", card=r["card"], unit=r["unit"], cold=cold, seconds=round(time.time() - start, 3),
                      cold_start_s=r["times"]["healthy_s"] if cold else None, cold_first_token_s=r["times"]["first_token_s"] if cold else None,
                      warmup_first_ms=r["times"]["warmup_first_ms"] if cold else None)
        return engines

    def submit(self, name, n):
        task = self.tasks[n]
        tops = sorted({path.split("/")[0] for path in task.files if not path.startswith("test_")})
        answer = self.ask("submit", job_id=name, role="fix", repo=f"job-{n}", base=self.repos[n], task=task.prompt, write_scope=tops, checks=["hidden"])
        self.note("submitted", job=name, task=task.id, state=answer["state"], position=answer["position"])

    def job(self, name):
        return self.ask("status", job_ids=[name])["jobs"][name]

    def turns(self, name):
        return [r for r in rows(self.dir / "engines/turns.jsonl") if r.get("job") == name]

    def ends(self, names, limit=960):
        """Wait for all these jobs. {name: when it was first seen at its end}"""
        found = {}

        def look():
            for name, job in self.ask("status", job_ids=list(names))["jobs"].items():
                if job["state"] in ENDS:
                    found.setdefault(name, time.time())
            return len(found) == len(names)
        self.until(look, f"the end of {', '.join(names)}", limit)
        return found

    def finish(self, name, submitted, ended=None):
        """Read the result, after waiting for it if need be, and decide by the controller's own check."""
        ended = ended or self.ends([name])[name]
        state, result, turns = self.job(name), self.ask("result", job_id=name), self.turns(name)
        passed = state["state"] == "done" and all(c["verdict"] == "pass" for c in result["checks"])
        first = next((r["at"] + r["first_ms"] / 1000 - submitted for r in turns if r["first_ms"]), None)
        self.note("result", job=name, state=state["state"], verified=passed, seconds=round(ended - submitted, 3), attempt=state["attempt"],
                  first_token_s=first and round(first, 3), first_ms=[r["first_ms"] for r in turns], steps=result["usage"]["steps"],
                  output_tokens=result["usage"]["output_tokens"], checks=result["checks"], stopped_by=result["stopped_by"], reason=result["reason"])
        if state["state"] in pool.DECIDABLE:
            verdict = dict(verdict="accept", patch_sha256=result["patch"]["sha256"]) if passed else dict(verdict="reject")
            decided = self.ask("decide", job_id=name, **verdict)
            self.note("decided", job=name, state=decided["state"], outcome=decided["outcome"])
            need(not passed or decided["outcome"] == "integrated", f"accept of {name}: {decided}")
        return state, passed

    def release(self, warm=False):
        start, before = time.monotonic(), {r["unit"] for r in self.records() if r["released"]}
        self.ask("release", mode="drain")
        back = self.until(lambda: (b := self.ask("release", mode="drain")["handback"])["state"] != "releasing" and b, "the handback", 120)
        seconds, self.held = round(time.monotonic() - start, 3), {}
        free = self.free()
        self.note("released", seconds=seconds, handback=back["state"], verified=back["verified"], cards=free,
                  engine_release_s=max([r["times"]["release_s"] for r in self.records() if r["released"] and r["unit"] not in before], default=None))
        need(back["verified"] and back["state"] == ("warm" if warm else "released"), f"handback {back}")
        need(warm or all(v is True for v in free.values()), f"cards not free: {free}")

    # -- Phases. Each returns True if it did what it must. --

    def cycle(self, n, warm=False):
        self.acquire()
        jobs = {f"cycle-{n}-{k}": n * len(self.cards) + k for k in range(len(self.cards))}    # The name is the sampling seed,
        start = {}                          # so `cold` and `warm` run equal pairs.
        for name, task in jobs.items():
            start[name] = time.time()
            self.submit(name, task)
        ends = self.ends(jobs)
        for name in jobs:
            self.finish(name, start[name], ends[name])      # A job that fails its tests is a result, not a fault of the pool.
        used = {r["card"] for name in jobs for r in self.turns(name)}
        need(len(used) == len(self.cards), f"jobs ran on {sorted(used)} only")
        self.release(warm)

    def cold(self):
        self.open("cold")
        for n in range(self.cycles):
            self.cycle(n)
        return len(self.records()) == self.cycles * len(self.cards)

    def warm(self):
        self.open("warm", warm_s=WARM_S)
        for n in range(self.cycles):
            self.cycle(n, warm=True)
        return len(self.records()) == len(self.cards)       # One cold start each

    def begun(self, name, n):
        """Submit a job and wait until it has done a step and has a turn running."""
        start = time.time()
        self.submit(name, n)
        state = self.until(lambda: (s := self.job(name)) and (s["state"] in ENDS or s["state"] == "running" and s["steps_used"] >= 1) and s, "a turn", 120)
        need(state["state"] == "running", f"{name} ended before the failure could be made")
        return start

    def kill(self):
        self.open("kill", expected=("engine_exited", "engine_crash"))
        engine = self.acquire()[0]
        start = self.begun("victim", 0)
        card = next(r["card"] for r in self.turns("victim"))
        engine = next(r for r in self.records() if r["card"] == card)
        unit = self.host.unit(engine["unit"])
        need(unit["alive"] and unit["description"] == "pool " + engine["nonce"] and unit["invocation"] == engine["invocation"],
             "the unit is not the one we started")
        killed = time.time()
        self.host.run("systemctl", "--user", "kill", "--signal=SIGKILL", engine["unit"])
        self.note("killed", unit=engine["unit"])
        state, _ = self.finish("victim", start)
        again = next((r["at"] + r["first_ms"] / 1000 - killed for r in self.turns("victim") if r["at"] > killed and r["first_ms"]), None)
        self.note("recovered", seconds=again and round(again, 3), engines=len(self.records()))
        self.release()
        return state["state"] == "done" and state["attempt"] == 1 and again is not None and len(self.records()) == len(self.cards) + 1

    def cancel(self):
        self.open("cancel")
        self.acquire()
        cut = None
        for n in range(3):                  # The job may be between two turns when the cancel arrives. Then try again.
            name = f"unwanted-{n}"
            self.submit(name, 0)
            self.until(lambda: self.job(name)["state"] in ENDS | {"running"}, "a turn", 120)
            time.sleep(.4 + .3 * n)
            asked = time.time()
            self.ask("cancel", job_id=name)
            state = self.until(lambda: (s := self.job(name))["state"] in ENDS and s, "the cancel", 30)
            cut = next((r for r in self.turns(name) if r["kind"] == "cancelled" and r["events"]), None)
            self.note("cancelled", job=name, state=state["state"], seconds=round(time.time() - asked, 3), events=cut and cut["events"])
            if state["state"] == "done":
                self.ask("decide", job_id=name, verdict="reject")
            if cut:
                break
        start = time.time()
        self.submit("wanted", 1)
        state, _ = self.finish("wanted", start)
        self.release()
        return cut is not None and state["state"] == "done" and len(self.records()) == len(self.cards)

    def lease(self):
        locks = [open(card["lease"], "rb") for card in self.cards]
        try:
            for lock in locks:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.open("lease")
            offer = self.call("offer", wants=[dict(role="fix", count=1)], repo="job-0")
            answer = self.call("acquire", offer_id=offer["offer_id"])
            self.note("refused", granted=offer["roles"]["fix"]["granted"], reasons=offer["reasons"], acquire=answer.get("error"))
            time.sleep(3)
            refused = "card_reserved" in offer["reasons"] and answer.get("error") == "capacity_changed" and not self.records()
        finally:
            for lock in locks:
                lock.close()
        self.acquire()                      # The lease is free again, so now the card can be had.
        self.release()
        return refused

    def restart(self):
        self.open("restart")
        self.acquire()
        start = self.begun("orphan", 0)
        self.controller.kill()              # Our own child
        self.controller.wait()
        self.note("controller_killed")
        time.sleep(1)
        before = self.records()
        alive = [self.host.unit(r["unit"])["alive"] for r in before]
        self.launch()
        lease = self.call("acquire", resume=self.held["lease"])
        need(lease["ok"], f"resume: {lease}")
        self.held["epoch"] = lease["epoch"]
        state, _ = self.finish("orphan", start)
        same = [r["unit"] for r in before] == [r["unit"] for r in self.records()]
        self.note("adopted", alive_without_controller=alive, same_engines=same, epoch=lease["epoch"], attempt=state["attempt"])
        self.release()
        return all(alive) and same and state["state"] == "done" and state["attempt"] == 2

    def run(self, phases):
        """Returns {phase: verdict} and whether all cards were proven free at the end."""
        verdicts, free = {}, True
        watcher = threading.Thread(target=self.watch, daemon=True)
        watcher.start()
        for self.phase in phases:
            verdict = "failed"
            try:
                self.note("begin", ram_gib=round(self.host.ram_gib(), 1), cards=[c["card"] for c in self.cards])
                verdict = "passed" if getattr(self, self.phase)() else "failed"
            except Exception as error:      # Evidence first, then the way out.
                verdict = "stopped" if self.halt else "failed"
                self.note("error", why=str(error) if isinstance(error, Halt) else repr(error))
            finally:
                try:
                    self.shut()
                except Exception as error:
                    self.halt = self.halt or f"the way out failed: {error!r}"
                    self.note("error", why=repr(error))
                cards = self.free()
                free = all(v is True for v in cards.values())
                self.halt = self.halt or self.trouble()     # The watcher may not have come round to it.
                verdicts[self.phase] = "stopped" if self.halt else verdict
                self.note("end", verdict=verdicts[self.phase], cards=cards, halt=self.halt)
            if self.halt or not free:
                break
        self.done.set()
        watcher.join()
        return verdicts, free


def summary(steps):
    """Median, least and most of each time, by phase."""
    names = dict(acquired=("seconds", "cold_start_s", "cold_first_token_s"), result=("first_token_s", "seconds"),
                 released=("seconds", "engine_release_s"))
    out = {}
    for row in steps:
        for key in names.get(row["step"], ()):
            if row.get(key) is not None:
                name = f"{row['step']}.{key}"
                if name == "acquired.seconds":      # The first one of the warm phase is a cold start.
                    name += ".new_process" if row["cold"] else ".warm_engine"
                out.setdefault(row["phase"], {}).setdefault(name, []).append(row[key])
    out = {phase: {k: dict(n=len(v), median=round(statistics.median(v), 3), least=min(v), most=max(v)) for k, v in part.items()} for phase, part in out.items()}
    for phase, part in out.items():
        jobs = [r["verified"] for r in steps if r["phase"] == phase and r["step"] == "result"]
        part["verified"] = f"{sum(jobs)} of {len(jobs)}"
    return out


def check(engine, host=None, out=None):
    """Read the state of every card once. No lock is taken, no port is bound, no request is sent, no file is written."""
    host = host or pool.Host()
    driver, okay = pool.QueuedDriver(engine, "/nonexistent", host, watch_s=3600), True
    driver.close()
    for card in engine["cards"]:
        try:
            pool.say(card["card"], json.dumps(host.gpu(card["uuid"])), "lease held by", host.holders(card["lease"]), f"RAM {host.ram_gib():.1f} GiB")
            driver._admit(pool.SimpleNamespace(card=card["card"], unit="pool-check", place=card))
            pool.say(card["card"], "ok: an engine could start now")
        except pool.Trouble as trouble:
            pool.say(card["card"], "refused:", trouble)
            okay = False
        except pool.HOST_ERRORS as error:
            pool.say(card["card"], "unreadable:", repr(error))
            okay = False
    ram = pool.RAM_START_GIB + pool.ENGINE_GIB * (len(engine["cards"]) - 1)
    if host.ram_gib() < ram:
        pool.say(f"refused: ram, {ram} GiB must be available")
        okay = False
    if out and shutil.disk_usage(out.parent).free < DISK_GIB * 2 ** 30:
        pool.say(f"refused: disk, {DISK_GIB} GiB must be free")
        okay = False
    pool.say("command:", " ".join(driver.commands[engine["cards"][0]["card"]]))
    return okay


def main(argv=None, host=None, **more):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--cards", type=lambda s: s.split(","), required=True, help="Card names of the configuration, comma-separated")
    cli.add_argument("--out", type=Path, help="New folder for all records")
    cli.add_argument("--phases", type=lambda s: s.split(","), default=list(PHASES), help="Default: " + ",".join(PHASES))
    cli.add_argument("--cycles", type=agentload.positive(int), default=10)
    cli.add_argument("--seed", type=int, default=agentload.MASTER)
    cli.add_argument("--ceiling", type=agentload.positive(float), help="Minutes for the whole run. Default: 90, for one cold cycle 30")
    cli.add_argument("--check", action="store_true", help="Read the state only")
    args = cli.parse_args(argv)
    try:
        engine = json.loads(args.config.read_text())
        known = {c["card"]: c for c in engine["cards"]}
        if not set(args.cards) <= set(known) or len(set(args.cards)) < len(args.cards) or not set(args.phases) <= set(PHASES):
            raise ValueError(f"cards are {sorted(known)}, phases are {PHASES}")
        engine["cards"] = [known[name] for name in args.cards]
        out = args.out and pool.outside_git(args.out)
        if out and (out.exists() or not out.parent.is_dir()):
            raise ValueError(f"{out} must be a new folder in one that exists")
        for phase in PHASES if out else ():
            pool.socket_place(out / phase / "controller")
        if args.check:
            return 0 if check(engine, host, out) else 3
        if not out:
            raise ValueError("--out is needed")
        if not check(engine, host, out):    # Refuse before anything is made.
            return 3
        agentload.sandbox_selftest()
        out.mkdir(mode=0o700)
        ceiling = args.ceiling or (30 if args.phases == ["cold"] and args.cycles == 1 else 90)
        rehearsal = Rehearsal(engine, out, max(2, args.cycles) if set(args.phases) - {"cold", "warm"} else args.cycles, args.seed, host, ceiling_s=60 * ceiling, **more)
    except (ValueError, KeyError, OSError, agentload.SandboxError) as error:
        cli.error(str(error))

    def interrupt(number, frame):
        rehearsal.signals += 1
        rehearsal.halt = rehearsal.halt or f"signal {number}"
    for number in pool.ending_signals():
        signal.signal(number, interrupt)
    try:
        verdicts, free = rehearsal.run(args.phases)
    except Exception as error:              # Not expected. The cards come first all the same.
        rehearsal.halt, verdicts = f"{rehearsal.halt or ''} {error!r}", {}
        with contextlib.suppress(Exception):
            rehearsal.shut()
        free = all(v is True for v in rehearsal.free().values())
    report = dict(verdicts=verdicts, cards_free=free, stopped_by=rehearsal.halt, meaning=MEANING)
    try:
        report["times"] = summary(rows(out / "steps.jsonl"))
        (out / "summary.json").write_text(json.dumps(report, indent=1))
    except Exception as error:              # The exit code and the line below matter more.
        pool.say("no summary file:", repr(error))
    pool.say(json.dumps(report, indent=1))
    pool.say("handback", "VERIFIED: cards free" if free else "NOT VERIFIED: look at the cards before anything else")
    return 4 if not free else 0 if not rehearsal.halt and list(verdicts.values()) == ["passed"] * len(args.phases) else 3


if __name__ == "__main__":
    raise SystemExit(main())
