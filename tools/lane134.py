"""Prepare, plan or serve a recorded Seppia long-context configuration."""
import argparse
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

import assets

ROOT = assets.ROOT.parent
EXE = ROOT / "runs/lane134/build/seppia"
ENV = {"COMBINE_RESTORE": "spec", "SEPPIA_CUDA_GRAPHS": "0"}
INPUTS = assets.SHARDS + ["dflash2/config.json", "dflash2/model.safetensors"]
M = 1 << 20


@dataclass(frozen=True)
class Profile:
    run: str
    workers: int
    budget: int
    pool: int = M
    direct: bool = False

    @property
    def slots(self):
        return max(4, self.workers)


PROFILES = {
    "solo256": Profile("solo146", 1, M//4),
    "solo512": Profile("solo147", 1, M//2),
    "solo1m": Profile("label149", 1, M, M, True),
    "solo2m": Profile("solo152", 1, 2*M, 2*M, True),
    "solo3m": Profile("solo153b", 1, 3*M, 3*M, True),
    "pair1m": Profile("pair150", 2, M, 2*M, True),
    "quad512": Profile("quad151", 4, M//2, 2*M, True),
    "four": Profile("four145", 4, M//4),
    "eight": Profile("cache134", 8, M//8),
}


def command(profile, action):
    p = PROFILES[profile]
    cmd = [str(EXE), action, str(assets.ROOT / assets.SHARDS[0]), "--ctx", str(p.pool),
           "--quant", "kv=int8,dense=int8,drafter=int8", "--prefill-chunk", "2048",
           "--draft-tokens", "7", "--drafter", "hybrid",
           "--drafter-path", str(assets.ROOT / "dflash2"), "--vision", "off",
           "--embed-host", "on", "--kv-host-budget", "off", "--kv-resident", "139264",
           "--kv-disk", "off", "--checkpoint-slots", "1", "--max-batch", str(p.slots),
           "--multi-slot-spec", "on"]
    if action == "plan":
        return cmd + ["--json"]
    if action != "serve":
        raise ValueError(action)
    if p.pool > M:
        cmd += ["--max-model-len", str(p.budget)]
    return cmd + ["--model-id", "qwen4-35b-a3b", "--host", "127.0.0.1", "--port", "18781"]


def check_plan(profile, plan):
    p = PROFILES[profile]
    if not plan.get("is_feasible"):
        raise RuntimeError(plan.get("reject_reason") or "Infeasible layout")
    shape = plan["layout_v1"]["shape"]
    expected = dict(ctx_tokens=p.pool, reserved_pages=p.pool//16, pool_slots=p.slots,
                    checkpoint_slots=1, suffix_slots=p.slots,
                    neural_slots=2 if p.pool == 3*M else p.slots,
                    verify_rows=112 if p.pool == 3*M else 128)
    for key, value in expected.items():
        if shape.get(key) != value:
            raise RuntimeError(f"Different layout for {key}: {shape.get(key)} vs {value}")
    if (plan["fitted_ctx_tokens"] != p.pool or plan["resident_pages"] != 8704
            or plan["spec"]["kind"] != "hybrid" or plan["resolved_kv_format"] != "int8"
            or plan["has_spilled_experts"] or plan["expert_ram_bytes"]
            or plan["expert_backing"] != "none" or plan["resident_layers"] != 40
            or plan["cards"][0]["estimated_free_vram_bytes"] < 512 * 2**20):
        raise RuntimeError("Memory plan differs from the recorded all-resident expert profile")


def idle(gpu, profile):
    def query(fields):
        return subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-" + fields,
                                        "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    device, name, free, power = query("gpu=uuid,name,memory.free,enforced.power.limit").split(", ")
    if gpu != device or name != "NVIDIA GeForce RTX 3090" or query("compute-apps=pid"):
        raise RuntimeError("Expected one idle RTX 3090 with this UUID")
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024
    print(f"Available RAM {ram} MiB, VRAM {free} MiB, limit {power} W", flush=True)
    if float(power) != 275 or int(free) <= 23100 or ram <= (50176 if profile == "solo3m" else 38912):
        raise RuntimeError("Outside the 275 W reference starting conditions. No settings changed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_subparsers(dest="action", required=True)
    for verb in ("verify", "fetch"):
        actions.add_parser(verb)
    for verb in ("show", "plan", "serve"):
        cmd = actions.add_parser(verb)
        cmd.add_argument("profile", choices=PROFILES)
        if verb != "show":
            cmd.add_argument("--gpu", required=True, help="Full idle 3090 UUID")
    args = ap.parse_args()
    if args.action == "show":
        print(shlex.join(["env", *(k+"="+v for k,v in ENV.items()), *command(args.profile, "serve")]))
        return
    for name in INPUTS:
        assets.ensure(name, args.action == "fetch")
    if args.action in ("verify", "fetch"):
        return
    if not re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", args.gpu):
        ap.error("Specify the full UUID")
    env = dict(os.environ, **ENV, CUDA_VISIBLE_DEVICES=args.gpu)
    idle(args.gpu, args.profile)
    plan = json.loads(subprocess.check_output(command(args.profile, "plan"), env=env, timeout=90))
    print(json.dumps(plan, indent=2), flush=True)
    check_plan(args.profile, plan)
    if args.action == "serve":
        idle(args.gpu, args.profile)
        os.execve(EXE, command(args.profile, "serve"), env)


if __name__ == "__main__":
    main()
