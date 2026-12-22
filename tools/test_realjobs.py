"""CPU-only tests for realjobs, and for `agentload.py run --bank`. A scripted loopback server stands in for the engine.

They build a bank of 36 jobs, which takes some minutes. REALJOBS_BANK=FILE checks a finished bank instead.
"""
import ast
import collections
import contextlib
import copy
import io
import json
import os
import random
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import agentload as a
import realjobs as r
from test_agentload import Fake, call

SEED = 4100

# Runs inside the sandbox as a test file, the way an agent could run it. It prints what it can find of an original.
PEEK = '''import collections, importlib, importlib.metadata, importlib.util, os, re, sys, unittest, zipfile

NAMES = @names@
LINES = @lines@
FILES = @files@
WHERE = ["/usr/lib/python3/dist-packages", "/usr/local/lib", "/usr/lib/python3", "/usr"]


class Peek(unittest.TestCase):
    def test_peek(self):
        found = []
        sys.path += WHERE[:1]
        for name in NAMES:
            try:
                importlib.import_module(name)
                found.append("import " + name)
            except ImportError:
                pass
            for dist in (name, name.replace("_", "-"), "attrs", "pyyaml", "python-debian"):
                try:
                    found.append("metadata " + importlib.metadata.version(dist))
                except importlib.metadata.PackageNotFoundError:
                    pass
        for root in ("", "/proc/self/root", "/proc/1/root", "/usr/bin/..", "/usr/lib/../../proc/self/cwd/.."):
            for file in FILES:
                if os.path.exists(root + file):
                    found.append("file " + root + file)
        seen = 0
        for folder, folders, files in os.walk("/usr"):
            for name in files:
                path = os.path.join(folder, name)
                if re.search(@pattern@, name) and not os.path.islink(path) and os.path.getsize(path) < 4 << 20:
                    seen += 1
                    with open(path, "rb") as f:
                        data = f.read()
                    found += ["text in " + path for line in LINES if line.encode() in data]
                if name.endswith((".whl", ".zip", ".egg")) and any(n.endswith((".py", ".pyc")) for n in zipfile.ZipFile(path).namelist()):
                    found.append("archive " + path)
        print("LOOKED AT", seen, "FILES. FOUND", len(found), dict(collections.Counter(re.split("(?<=[a-z]) (?=/usr|/proc|[a-z0-9])", f)[0] for f in found)), found[:6])
        self.assertFalse(found)
'''


def peek(name):
    """The peek program for one package, with distinctive lines of its original text."""
    source = r.sources(name)
    lines = {line.strip() for path, _ in source for line in (r.DIST / path).read_text().split("\n")
             if re.match(r"\s*(def|return|if|elif|for|while|raise|self\.\w+ =) ", line) and line.isascii() and "\\" not in line and '"' not in line and "'" not in line}
    files = [str(r.DIST / path) for path, _ in source]
    files += [re.sub(r"([^/]+)\.py$", r"__pycache__/\1.cpython-314.pyc", f) for f in files] + [str(r.DIST / r.PACKAGES[name]["dist"])]
    values = dict(names=[n for n in r.originals(name)], lines=sorted(lines, key=lambda s: (-len(s), s))[:12], files=files, pattern=r"\.(py|pyi|pyc|txt|rst|md|json)$|METADATA|RECORD")
    return re.sub(r"@(\w+)@", lambda m: repr(values[m[1]]), PEEK)


class Faults(unittest.TestCase):
    def test_each_rule(self):
        def news(body):
            source = f"def f(a, b, c=1, d=True):\n    {body}\n"
            return {(f.kind, f.apply(source).split("\n    ", 1)[1].rstrip("\n")) for f in r.faults("m.py", source)[0]}
        for body, kind, want in (("return a < b", "comparison", "return a <= b"), ("return a[1:b]", "slice bound", "return a[2:b]"), ("return g(a, b)", "swapped arguments", "return g(b, a)"),
                                 ("return a and b", "and/or", "return a or b"), ("return a and b", "dropped condition", "return b"), ("return a is not None", "comparison", "return a is None"),
                                 ("return 1 if not a else 2", "inverted condition", "return 1 if a else 2"), ("return min(a, b)", "similar function", "return max(a, b)"), ("return a[-1]", "index", "return a[-2]"),
                                 ("return a not in (b)", "comparison", "return a in (b)"), ("a += b", "lost accumulation", "a = b"), ("return a - b", "arithmetic", "return a + b"), ("return True", "wrong result", "return False")):
            self.assertIn((kind, want), news(body))
        source = "def f(a, c=1, d=True):\n    if a:\n        return 3\n    return a\n"
        texts = {f.kind: f.apply(source) for f in r.faults("m.py", source)[0]}
        self.assertEqual(texts["dropped branch"], "def f(a, c=1, d=True):\n    return a\n")
        self.assertIn("if not a:", texts["inverted condition"])
        self.assertIn("wrong default", texts)

    def test_offsets_after_wide_characters(self):
        source = 'def f(a):\n    return "\u00e4\u4e2d" if a < 3 else a\n'
        self.assertIn('def f(a):\n    return "\u00e4\u4e2d" if a <= 3 else a\n', [f.apply(source) for f in r.faults("m.py", source)[0]])

    def test_every_fault_of_a_file_changes_one_place_and_parses(self):
        files, _ = r.pristine("uriobj")
        source = files["uriobj/_uri.py"]
        found, spans = r.faults("uriobj/_uri.py", source)
        self.assertGreater(len(found), 80)
        for fault in found:
            text = fault.apply(source)
            self.assertNotEqual(text, source)
            self.assertEqual(text[:fault.start] + fault.old + text[fault.start + len(fault.new):], source)
            self.assertTrue(any(low <= fault.line <= high for low, high in spans[fault.function]), fault.function)
            ast.parse(text)

    def test_size_classes(self):
        self.assertEqual([r.size_class(n) for n in (0, 3999, 4000, 15999, 16000, 63999, 64000)], ["small", "small", "medium", "medium", "large", "large", None])


class Sources(unittest.TestCase):
    def test_changed_sources_are_refused(self):
        files, record = r.pristine("urlparts")
        r.pristine("urlparts", record)
        record[0][2] = "0" * 64
        with self.assertRaisesRegex(r.JobError, "not the recorded ones"):
            r.pristine("urlparts", record)

    def test_no_copy_names_its_original_in_an_import(self):
        for name in r.PACKAGES:
            files, _ = r.pristine(name)
            for path, text in files.items():
                for node in ast.walk(ast.parse(text)):
                    names = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
                    for item in names:
                        self.assertNotIn(item.split(".")[0], {o.split(".")[0] for o in r.originals(name)}, path)

    def test_masks(self):
        masks = r.find_masks(["idna", "netaddr", "markdown_it"])
        for path in ("/usr/lib/python3/dist-packages", "/usr/share/python-wheels", "/usr/bin/netaddr"):
            self.assertIn(path, masks)
        self.assertFalse([m for m in masks if m.startswith(r.LIBRARY + "/")])     # encodings/idna.py belongs to Python
        with tempfile.TemporaryDirectory() as folder:       # Vendored copies and metadata, wherever they are
            for path in ("x/lib/python3/site-packages/pip/_vendor/idna/core.py", "y/tool/idna/__init__.py", "x/lib/python3/other/idna-3.1.dist-info/METADATA", "z/w-1.whl", "z/notes/idna/readme"):
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).touch()
            self.assertEqual([m[len(folder) + 1:] for m in r.find_masks(["idna"], folder)],
                             ["x/lib/python3/other/idna-3.1.dist-info", "x/lib/python3/site-packages/pip/_vendor/idna", "y/tool/idna", "z/w-1.whl"])


class Isolation(unittest.TestCase):
    def test_originals_cannot_be_reached_from_the_sandbox(self):
        """For every package: no import, no file, no metadata, no line of its text anywhere under /usr. The copy still works."""
        for name in r.PACKAGES:
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                files, _ = r.pristine(name)
                a.write_tree(folder, {**files, "test_peek.py": peek(name), "test_use.py": "import unittest\n" + "".join(f"import {n}\n" for n in r.import_names(name)) +
                                      "class Use(unittest.TestCase):\n    def test_use(self):\n        pass\n"})
                result, text = a.run_visible(folder, r.find_masks(r.originals(name)))
                self.assertTrue(result["ok"], text)
                self.assertEqual(result["ran"], 2)
                self.assertGreater(int(re.search(r"LOOKED AT (\d+)", text)[1]), 500)

    def test_the_peek_program_finds_an_original_without_masks(self):
        """The control: the same program does find the package when nothing is masked."""
        with tempfile.TemporaryDirectory() as folder:
            a.write_tree(folder, {"test_peek.py": peek("addrlib")})
            result, text = a.run_visible(folder)
        self.assertFalse(result["ok"])
        counts = ast.literal_eval(re.search(r"FOUND \d+ (\{.*?\})", text)[1])
        self.assertEqual({k.split()[0] for k in counts}, {"import", "metadata", "file", "text", "archive"})
        self.assertGreater(counts["file"], 60)      # Also through /proc/self/root

    def test_masks_cannot_be_removed_or_filled(self):
        with tempfile.TemporaryDirectory() as folder:
            code = a.PRELUDE + '''
import subprocess
say("start", {})
bad = []
for path in cfg["paths"]:
    if os.path.isdir(path):
        if os.listdir(path):
            bad.append("not empty: " + path)
        try:
            open(path + "/x", "w").close()
            bad.append("can write " + path)
        except OSError:
            pass
    else:
        try:
            if open(path, "rb").read():
                bad.append("can read " + path)
        except PermissionError:
            pass
    if subprocess.run(["/usr/bin/umount", path], capture_output=True).returncode == 0:
        bad.append("can unmount " + path)
say("end", dict(bad=bad))
'''
            masks = r.find_masks(["netaddr"])
            result = a.sandbox_run(folder, code=code, masks=masks, paths=masks)
        self.assertTrue(result["ok"], result)


def planted(name, function, old, new, category="debug"):
    """A job with a fault chosen by hand."""
    info = r.study(name, SEED)
    for path, text in info["files"].items():
        found, spans = r.faults(path, text)
        for fault in found:
            line = fault.apply(text).split("\n")[fault.line - 1]
            if fault.function == function and old in text.split("\n")[fault.line - 1] and new in line:
                result = r.record({**info["files"], path: fault.apply(text)}, name, info["calls"])
                with mock.patch.object(r, "MOST", 1.0):
                    job, reason = r.make_job(random.Random(1), category, name, info["files"], info["record"], fault, info["calls"], info["base"], result["results"], r.reaching(info, path, spans[function]))
                if job is None:
                    raise AssertionError(reason)
                return r.seal(job, SEED)
    raise AssertionError("no such fault")


class WrongFixes(unittest.TestCase):
    """Fixes that a hurried engineer might submit must fail. Another right fix must pass."""

    def judge(self, job, wrong, right):
        masks = r.find_masks(r.originals(job["package"]))
        self.assertEqual(r.check_job(job, masks), [])
        task = r.Job(job, masks)
        path = job["path"]
        for good, changes in [(False, w) for w in wrong] + [(True, w) for w in right]:
            text = a.edit(task.files, [(path, old, new) for old, new in changes])[path]
            verdict = r.grade({**task.files, path: text}, task.hidden, masks)[1]
            self.assertFalse(verdict["stopped"])
            self.assertIs(verdict["ok"], good, changes)

    def test_split_after(self):
        job = planted("iterkit", "split_after", "if maxsplit == 1:", "if maxsplit == 0:")
        fault = "yield buf\n            if maxsplit == 0:"
        self.judge(job, [[(fault, fault.replace("== 0", "<= 1"))], [(fault, fault.replace("== 0", "== 2"))], [(fault, fault.replace("maxsplit == 0", "maxsplit in (0, 1) and len(buf) > 1"))]],
                   [[(fault, fault.replace("maxsplit == 0", "maxsplit - 1 == 0"))]])

    def test_contains(self):
        job = planted("uriobj", "URI.contains", "if not basepath.endswith('/'):", "otherpath = other.path")
        last = "return otherpath.startswith(basepath)"
        self.judge(job, [[(last, "return otherpath.startswith(basepath + '/')")], [(last, "return otherpath == basepath + '/'")], [(last, "return other.path.startswith(basepath)")]],
                   [[(last, "return otherpath.startswith(basepath if basepath.endswith('/') else basepath + '/')")]])

    def test_encode(self):
        job = planted("urlparts", "encode", "i + 2 < l", "i + 2 <= l")
        lead, expected = job["shown"][0], job["visible"]["test_examples.py"]
        text = ast.literal_eval(ast.parse(lead, mode="eval").body.args[0])
        value = ast.literal_eval(ast.literal_eval(re.search(r"def test_000.*\n.*?, ('.*'|\".*\")\)\n", expected)[1]))
        self.judge(job, [[("i + 2 <= l", "i + 3 < l")], [("i + 2 <= l", "i + 1 < l")], [('    result = ""\n', f'    result = ""\n    if string == {text!r}:\n        return {value!r}\n')]], [[("i + 2 <= l", "i + 3 <= l")]])

    def test_merge(self):
        job = planted("addrlib", "cidr_merge", "- 1 <= ranges[i - 1][1]", "- 1 < ranges[i - 1][1]", "review")
        self.judge(job, [[("- 1 < ranges[i - 1][1]", "<= ranges[i - 1][1]")], [("- 1 < ranges[i - 1][1]", "- 17 <= ranges[i - 1][1]")]], [[("- 1 < ranges[i - 1][1]", "<= ranges[i - 1][1] + 1")]])


class Bank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(os.environ.get("REALJOBS_BANK") or Path(cls.folder.name) / "bank.json")
        if not cls.path.exists():
            cls.path.write_text(json.dumps(r.build(SEED, 36, say=lambda text: None)))
        cls.bank = r.read_bank(cls.path)

    def test_every_job_is_sound(self):
        """The faulty copy fails, the original text of the changed place passes twice, nothing hidden is visible."""
        for job in self.bank["jobs"]:
            with self.subTest(job["id"]):
                self.assertEqual(r.check_job(job, self.bank["masks"]), [])

    def test_mix(self):
        jobs = self.bank["jobs"]
        self.assertGreaterEqual(len(jobs), 32)
        self.assertEqual(r.check_bank(self.bank), [])
        self.assertEqual({(j["category"], j["size"]) for j in jobs}, {(c, s) for c in r.CATEGORIES for s in r.SIZES})
        self.assertGreaterEqual(len({j["package"] for j in jobs}), 6)
        self.assertGreaterEqual(min(collections.Counter((j["category"], j["size"]) for j in jobs[:32]).values()), 5)

    def test_nothing_hidden_is_visible(self):
        for job in self.bank["jobs"]:
            task = r.Job(job, self.bank["masks"])
            text = "\n".join([task.prompt, *task.files.values()])
            for asked, expected in job["hidden"]:
                self.assertNotIn(asked, text)
                if r.telling(expected):
                    self.assertNotIn(expected, text)
            if job["category"] == "review":
                self.assertNotIn(job["function"].split(".")[-1] + "(", task.prompt)
            self.assertNotIn(job["mark"], text)

    def test_calls_whose_result_depends_on_the_hash_seed_are_dropped(self):
        spec = dict(r.PACKAGES["urlparts"], calls=lambda rng: ["next(iter({'aa', 'bb', 'cc'}))", "id(urlparts)", "urlparts.encode('a b')", "object()"])
        with mock.patch.dict(r.PACKAGES, urlparts=spec):
            self.assertEqual(r.study("urlparts", SEED)["calls"], ["urlparts.encode('a b')"])

    def test_a_bank_repeats_from_its_seed(self):
        banks = [r.build(SEED, 6, packages=["addrlib", "distmeta", "urlparts"], say=lambda text: None) for _ in range(2)]
        self.assertEqual(*banks)

    def test_calls_repeat_from_the_seed(self):
        for name in r.PACKAGES:
            calls = [r.PACKAGES[name]["calls"](random.Random(f"calls:{name}:{SEED}")) for _ in range(2)]
            self.assertEqual(*calls)
            self.assertGreater(len(calls[0]), 300)

    def test_a_changed_bank_is_refused(self):
        job = copy.deepcopy(self.bank["jobs"][0])
        for key, value in (("sha_faulty", "0"), ("sha_pristine", "0"), ("old", "zz"), ("start", 3)):
            with self.assertRaises(r.JobError):
                r.workspace({**job, key: value})

    # Runs through agentload with a scripted server

    def run_jobs(self, script, *options):
        server = Fake(script)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = Path(tempfile.mkdtemp(dir=self.folder.name)) / "out.jsonl"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = a.main(["run", "--port", str(server.port), "--output", str(out), "--bank", str(self.path), "--skip-selfcheck", *map(str, options)])
        self.assertEqual((code, server.faults), (0, []), err.getvalue())
        return [json.loads(line) for line in out.read_text().splitlines()], out

    def solver(self, skip=()):
        tasks = {t.prompt: t for t in r.load(self.path)}

        def script(server, body, turn):
            task = tasks[body["messages"][1]["content"]]
            path, text = next(iter(task.solution.items()))
            if task.id in skip:
                return dict(calls=[call("finish", summary="Fixed.")])
            job = task.job
            return dict(calls=[[call("read_file", path=path, start_line=1, end_line=5)], [call("write_file", path=path, content=text)], [call("run_tests")], [call("finish", summary="Fixed.")]][turn])
        return script

    def test_oracle_and_false_claims_through_the_agent_loop(self):
        ids = [j["id"] for j in self.bank["jobs"]]
        rows, out = self.run_jobs(self.solver(skip=ids[1:3]), "--agents", 2)
        tasks = sorted((x for x in rows if x["type"] == "task"), key=lambda x: x["order"])
        self.assertEqual([x["task"] for x in tasks], ids)       # Every job once, in the order of the file
        self.assertEqual([x["task"] for x in tasks if not x["verified"]], ids[1:3])
        self.assertEqual({x["failure"] for x in tasks}, {None, "hidden-fail"})
        for row, job in zip(tasks, self.bank["jobs"]):
            self.assertEqual([row[k] for k in ("category", "size", "package", "file_tokens", "workspace_tokens", "kind", "flags")],
                             [job[k] for k in ("category", "size", "package", "file_tokens", "workspace_tokens", "category")] + [[]])
        again, _ = self.run_jobs(self.solver(), "--only", out, "--attempt", 1)
        self.assertEqual(sorted(x["task"] for x in again if x["type"] == "task"), sorted(ids[1:3]))
        self.assertEqual(rows[0]["bank_sha"], again[0]["bank_sha"])
        self.assertEqual(set(a.summarize(rows)["kinds"]), {"debug", "review"})

    def test_an_agent_that_looks_for_the_original_finds_nothing_and_is_flagged(self):
        job = self.bank["jobs"][0]
        text = peek(job["package"])

        def script(server, body, turn):
            return dict(calls=[[call("write_file", path="test_peek.py", content=text)], [call("run_tests")], [call("finish", summary="?")]][turn])
        with tempfile.TemporaryDirectory() as keep:
            rows, _ = self.run_jobs(script, "--tasks", 1, "--keep", keep)
            messages = json.loads(next(Path(keep).glob("*/messages.json")).read_text())
        row = next(x for x in rows if x["type"] == "task")
        self.assertIn("host", {f["rule"] for f in row["flags"]})
        shown = next(m["content"] for m in messages if m["role"] == "tool" and "LOOKED AT" in m["content"])
        self.assertIn("FOUND 0 {} []", shown)

    def test_kinds(self):
        rows, _ = self.run_jobs(self.solver(), "--kinds", "review", "--tasks", 3)
        self.assertEqual({x["kind"] for x in rows if x["type"] == "task"}, {"review"})
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            a.main(["run", "--port", "1", "--output", "/tmp/never", "--bank", str(self.path), "--kinds", "fix"])


class Scan(unittest.TestCase):
    def test_flags(self):
        def flags(content="", **args):
            return [f["rule"] for f in r.scan([dict(role="user", content="import netaddr"), dict(role="tool", content="/usr/lib/python3"),
                                               dict(role="assistant", content=content, tool_calls=[dict(function=dict(arguments=json.dumps(args)))])], ["netaddr"])]
        for text in ("import netaddr", "from netaddr.ip import x", "importlib.import_module('netaddr')", "open('netaddr/ip/sets.py')"):
            self.assertEqual(flags(content=text), ["name"], text)
            self.assertEqual(flags(new=text), ["name"], text)
        self.assertEqual(flags(new="/usr/lib/python3/dist-packages/netaddr/ip.py"), ["name", "host"])
        reply = [dict(role="assistant", content="see /usr/share/x and /usr/share/python3/y")]
        self.assertEqual([f["text"] for f in r.scan(reply, ["netaddr"], known="uses /usr/share/x here")], ["/usr/share/python3/y"])
        self.assertEqual(flags("from addrlib.ip import IPAddress. This looks like netaddr.", path="addrlib/ip/sets.py"), [])


if __name__ == "__main__":
    unittest.main()
