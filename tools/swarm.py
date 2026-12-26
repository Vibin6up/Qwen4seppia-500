"""Fetch, check or run the upstream Seppia release used for SWARM87B."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile

import assets
import serve

RELEASE = assets.ROOT / "seppia-0.8.5-cu134"
URL = "https://github.com/sfumato-ai/seppia/releases/download/v0.8.5/seppia-linux-x86_64-cu134.tar.gz"
ARCHIVE = "1baf50e755eaad3ce2c13f6232788f845b87054224c26716a63b3ad8bd406bc7"
RUNTIME = {
    "bin/seppia": "69cc37f2cfa2a435e0c330e2dd6f4db60e74a8186e1971b49b82f4a1c3d9135b",
    "lib/libcublasLt.so.13": "d3b51f2253ba58f0a7f299b883bc6b4f3a27f81701c9ab15accb3bd770a91669",
    "lib/libcudart.so.13": "7fb00519a24512bf677b59e87921e5c05aac8246ceb6a57435c0d9dfeef364f6",
}
INPUTS = assets.SHARDS + ["dflash2/config.json", "dflash2/model.safetensors"]


def check_file(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def check_release(folder):
    for name, digest in RUNTIME.items():
        check_file(folder / name, digest)
    if not os.access(folder / "bin/seppia", os.X_OK):
        raise ValueError("Seppia is not executable")


def prepare(fetch):
    if fetch and not RELEASE.exists():
        assets.ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=assets.ROOT) as tmp:
            archive, stage = Path(tmp) / "release.tar.gz", Path(tmp) / "stage"
            subprocess.run(["curl", "--fail", "--location", "--proto", "=https",
                            "--proto-redir", "=https", "--retry", "2", "--output",
                            str(archive), URL], check=True)
            check_file(archive, ARCHIVE)
            with tarfile.open(archive) as tar:
                tar.extractall(stage, filter="data")
            check_release(stage)
            stage.rename(RELEASE)
    else:
        check_release(RELEASE)
    for name in INPUTS:
        assets.ensure(name, fetch)


def command():
    return [
        str(RELEASE / "bin/seppia"), "serve", str(assets.ROOT / assets.SHARDS[0]),
        "--ctx", "131072", "--quant", "kv=int8,dense=int8,drafter=int8",
        "--prefill-chunk", "2048", "--draft-tokens", "7", "--drafter", "hybrid",
        "--drafter-path", str(assets.ROOT / "dflash2"), "--vision", "off",
        "--embed-host", "on", "--kv-host-budget", "6GiB", "--kv-disk", "off",
        "--max-batch", "8", "--multi-slot-spec", "on", "--model-id", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "18781",
    ]


def history_command():
    flags, env = serve.command("daily", 18781, 262144, vision=False)
    index = flags.index("--kv-disk")
    flags[index:index] = ["--kv-host-budget", "20GiB"]
    return flags, env


def check_host(gpu):
    def query(field):
        return subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-" + field, "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()

    uuid, free, power = query("gpu=uuid,memory.free,enforced.power.limit").split(", ")
    if uuid != gpu or query("compute-apps=pid"):
        raise RuntimeError("GPU mismatch or occupied device. Use an idle GPU.")
    with open("/proc/meminfo") as meminfo:
        ram = int(next(line for line in meminfo if line.startswith("MemAvailable:")).split()[1]) // 1024
    print(f"Free GPU {free} MiB, available RAM {ram} MiB, enforced limit {power} W", flush=True)
    if int(free) <= 23100 or ram <= 38912:
        raise RuntimeError("Below the SWARM87B starting memory thresholds")
    if power == "[N/A]" or float(power) != 310:
        print("Power limit differs from the 310 W reference. Record it with your results.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "verify", "show"):
        actions.add_parser(action)
    actions.add_parser("serve").add_argument("--gpu", required=True, help="Full idle GPU UUID")
    history = actions.add_parser("history").add_mutually_exclusive_group(required=True)
    history.add_argument("--show", action="store_true")
    history.add_argument("--gpu", help="Full idle GPU UUID")
    args = parser.parse_args()
    if args.action == "history" and args.show:
        flags, env = history_command()
        print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *flags]))
        return
    if args.action == "show":
        print(shlex.join(command()))
        return
    if args.action in ("serve", "history") and not re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", args.gpu
    ):
        parser.error("Expected one full GPU UUID")
    if args.action == "history":
        flags, env = history_command()
        if not Path(flags[0]).is_file():
            parser.error("Build daily first")
        for name in assets.FILES:
            if not name.startswith("mmproj"):
                assets.ensure(name, False)
        check_host(args.gpu)
        os.execve(flags[0], flags, dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, **env))
        return
    prepare(args.action == "fetch")
    if args.action == "serve":
        check_host(args.gpu)
        flags = command()
        os.execve(flags[0], flags, dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu))


if __name__ == "__main__":
    main()
