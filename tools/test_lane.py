"""Offline tests. No model, downloads or GPU calls."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import lane134 as lane
import lane_bench as bench


def fake_stats():
    return dict(kv=dict(max_tokens=lane.M, format="int8", resident_active=True, resident_pages=8704),
                drafter=dict(kind="hybrid"), has_vision=False, batch=dict(max=4),
                spill=dict(active=False, off_gpu_expert_bytes=0), perf_gates=dict(fallback_notes=[]))


class Lane(unittest.TestCase):
    def test_replay_offline(self):
        profile = "solo256"
        p = lane.PROFILES[profile]
        replies = {}
        for kind in bench.SHORT + bench.LONG:
            item = bench.fixture(profile, kind, 0)
            _, target, _, idx = item
            if idx is not None:
                _, goal, key = bench.task("edit" if kind == "shortedit" else kind, idx)
                target = {"tool": json.dumps(goal), "shortedit": goal, "code":
                          f'def {key}(items):\n    """Linear space and time."""\n    return list(dict.fromkeys(items))'}[kind]
            replies[bench.sha(json.dumps(item[0]))] = (target, idx is None)

        def respond(req, timeout):
            if isinstance(req, str):
                self.assertEqual(req, "http://127.0.0.1:18781/v1/stats")
                return io.BytesIO(json.dumps(fake_stats()).encode())
            self.assertEqual(req.full_url, "http://127.0.0.1:18781/v1/chat/completions")
            data = json.loads(req.data)
            answer, long = replies[bench.sha(json.dumps(data["messages"]))]
            self.assertEqual(data.get("seed"), 8110 if long else None)
            event = dict(choices=[dict(delta={"content": answer}, finish_reason="stop")],
                         usage=dict(prompt_tokens=p.budget-512 if long else 90, completion_tokens=24,
                                    prompt_tokens_details=dict(cached_tokens=p.budget-528 if long else 0)))
            return io.BytesIO(b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n")
        log = io.StringIO()
        with patch.object(bench.local, "open", respond), contextlib.redirect_stdout(io.StringIO()):
            result = bench.run(profile, log, lambda: None)
        self.assertEqual((result["passed"], result["total"], result["warm_tokens"]), (8, 8, 96))
        self.assertEqual(len(log.getvalue().splitlines()), 10)

    def test_wrong_marker_or_format(self):
        item = bench.fixture("eight", "edit", 0)
        other = bench.fixture("eight", "edit", 1)[1]
        for answer, reason, expected in [(other, "stop", (False, True)),
                                         ("Line 1: "+item[1], "stop", (False, False)),
                                         (item[1], "length", (False, False)),
                                         (item[1], "stop", (True, False))]:
            self.assertEqual(bench.check("edit", item, answer, reason, bench.markers(other)), expected)

    def test_missing_done(self):
        with self.assertRaises(RuntimeError):
            bench.read_stream(io.BytesIO(b'data: {"choices":[]}\n'))

    def test_missed_cache_and_overlap(self):
        p = lane.PROFILES["eight"]
        r = dict(ok=True, foreign=False, prompt=p.budget-512, cached=p.budget-530,
                 nt=24, first=1, last=2)
        bench.validate(p, "cached", [r, r])
        for bad in (dict(cached=0), dict(first=3, last=4), dict(ok=False), dict(foreign=True)):
            with self.assertRaises(RuntimeError):
                bench.validate(p, "cached", [r, {**r, **bad}])

    def test_3m_shape_and_spill(self):
        shape = dict(ctx_tokens=3*lane.M, reserved_pages=3*lane.M//16, pool_slots=4,
                     checkpoint_slots=1, suffix_slots=4, neural_slots=2, verify_rows=112)
        plan = dict(is_feasible=True, layout_v1=dict(shape=shape), fitted_ctx_tokens=3*lane.M,
                    resident_pages=8704, spec=dict(kind="hybrid"), resolved_kv_format="int8",
                    has_spilled_experts=False, expert_ram_bytes=0, expert_backing="none",
                    resident_layers=40, cards=[dict(estimated_free_vram_bytes=600*lane.M)])
        lane.check_plan("solo3m", plan)
        for change in (dict(expert_ram_bytes=1), dict(fitted_ctx_tokens=lane.M),
                       dict(layout_v1=dict(shape={**shape, "neural_slots": 4}))):
            with self.assertRaises(RuntimeError):
                lane.check_plan("solo3m", {**plan, **change})

    def test_pool_vs_per_sequence(self):
        for name, p in lane.PROFILES.items():
            cmd = lane.command(name, "serve")
            self.assertEqual(int(cmd[cmd.index("--ctx")+1]), p.pool)
            self.assertEqual(int(cmd[cmd.index("--max-batch")+1]), p.slots)
            self.assertEqual("--max-model-len" in cmd, p.pool > lane.M)
            if p.pool > lane.M:
                self.assertEqual(int(cmd[cmd.index("--max-model-len")+1]), p.budget)
            self.assertEqual(cmd[-4:], ["--host", "127.0.0.1", "--port", "18781"])

    def test_cold_stats(self):
        info = fake_stats()
        info["kv"].update(resident_active=False, resident_pages=0)
        bench.validate_stats(lane.PROFILES["four"], info, before_warmup=True)
        with self.assertRaises(RuntimeError):
            bench.validate_stats(lane.PROFILES["four"], info)
        info["kv"]["max_tokens"] = 123
        with self.assertRaises(RuntimeError):
            bench.validate_stats(lane.PROFILES["four"], info, before_warmup=True)

    def test_dropped_pages(self):
        data = fake_stats()
        data["perf_gates"]["fallback_notes"].append({"tag": "kv_resident_overflow", "count": 1})
        with self.assertRaises(RuntimeError):
            bench.validate_stats(lane.PROFILES["four"], data)
