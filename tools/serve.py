"""Start one local, single-user server. Never stop an existing process."""
import argparse
import os
from pathlib import Path
import re
import subprocess

from assets import FILES, ROOT, SHARDS, verify


CHECKPOINT = ("daily", "fable")  # profiles that keep the extra PREFIX43 checkpoint
PAIRED = ("fable",)  # builds with the paired kernel (patch 22): same output, about 0.6% faster
WIDE = ("fable",)  # builds with the wide-verification repairs (patches 10 and 15)


WIDE_MARK = "They are a point proposal without scores"  # a line that patch 15 adds to spec.cpp


def wide_ready(exe):
    """True when the source tree that build.sh leaves beside this binary has the wide-path repairs.

    --build can point the fable profile at any folder under runs/, including a build that gives wrong
    text with wide verification on. The profile name alone therefore proves nothing."""
    source = Path(exe).parent.parent / "source" / "src" / "models" / "qwen4" / "spec.cpp"
    try:
        return WIDE_MARK in source.read_text(errors="replace")
    except OSError:
        return False


def command(profile, port, ctx, vision=True, draft=True, build=None, wide=False):
    """Flags and environment for one server. build names the folder under runs/, default the profile.

    wide lets a suffix match of 15 to 127 tokens be verified in one round. Only the fable build may use
    it: without patches 10 and 15 it gives wrong text beyond 2,048 tokens of context."""
    if not 1024 <= port <= 65535 or not 4096 <= ctx <= 262144:
        raise ValueError("Use port 1024–65535 and context 4096–262144")
    if not draft and profile != "stock":
        raise ValueError("Use stock for the no-drafter control")
    if wide and profile not in WIDE:
        raise ValueError("Wide verification needs the fable build")
    exe = ROOT.parent / "runs" / (build or profile) / "build" / "seppia"
    flags = [str(exe), "serve", str(ROOT / SHARDS[0]), "--ctx", str(ctx),
             "--quant", "kv=fp8,dense=int8,draft=int8,vision=int8", "--prefill-chunk", "2048"]
    if draft:
        flags += ["--drafter", "hybrid", "--drafter-path", str(ROOT / "dflash2")]
    else:
        flags += ["--drafter", "none"]
    if vision:
        flags += ["--vision", str(ROOT / "mmproj-F16.gguf"), "--max-images", "100",
                  "--max-image-tokens", str(min(196608, ctx * 3 // 4))]
    else:
        flags += ["--vision", "off"]
    flags += ["--kv-disk", "off", "--no-qcache", "--model-id", "qwen4-35b-a3b"]
    if draft and not wide:
        # An explicit value also caps suffix drafts at that length, which keeps wide verification off.
        flags += ["--draft-tokens", "7"]
    env = {"S500_EXTRA_CHECKPOINT": "1" if profile in CHECKPOINT else "0"}
    if profile != "stock":
        flags += ["--auto-tool-grammar", "on", "--thinking-share", "0.75"]
        env.update(NET22=str(ROOT / "soft.bin"), NET23=str(ROOT / "full.bin"),
                   ROWS23=str(ROOT / "rows.f16"))
        if profile == "replay":
            env["ORDER23"] = "2" * 193
    if profile in PAIRED:
        env["HF_K_HCPAIR"] = "1"
    return flags + ["--host", "127.0.0.1", "--port", str(port)], env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["stock", "tune28", "daily", "fable", "replay"])
    parser.add_argument("--build", help="Folder under runs/ holding the build. Default is the profile name")
    parser.add_argument("--gpu", required=True, help="One full GPU UUID from nvidia-smi -L")
    parser.add_argument("--port", default=18500, type=int)
    parser.add_argument("--ctx", default=262144, type=int)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--no-drafter", action="store_true", help="Stock only")
    parser.add_argument("--wide", action="store_true",
                        help="Fable only: verify long suffix matches in one round. About 1.9x on copied or "
                             "lightly edited text; replies can differ from the default for the same request")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show flags without accessing the GPU or model files")
    args = parser.parse_args()
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", args.gpu):
        parser.error("Expected one full GPU UUID")
    if args.wide and args.profile not in WIDE:
        parser.error("--wide needs the fable profile")
    flags, extra = command(args.profile, args.port, args.ctx, not args.text_only, not args.no_drafter,
                           args.build, args.wide)
    if args.wide and not wide_ready(flags[0]):
        parser.error("--wide needs a build whose source has patches 10 and 15; the source beside "
                     f"{Path(flags[0]).parent.parent.name} does not, or is missing")
    if args.dry_run:
        print(flags, extra)
        return
    if not Path(flags[0]).is_file():
        parser.error("Build the selected profile first")
    for name in FILES:
        if args.profile == "stock" and name in ("rows.f16", "soft.bin", "full.bin"):
            continue
        if args.text_only and name.startswith("mmproj"):
            continue
        if args.no_drafter and name.startswith("dflash2/"):
            continue
        verify(ROOT / name, name)
    def query(field):
        return subprocess.check_output(["nvidia-smi", "-i", args.gpu, "--query-" + field,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    if query("gpu=uuid") != args.gpu or query("compute-apps=pid"):
        parser.error("GPU mismatch or occupied GPU. Select an idle device.")
    print("Starting", args.profile, "on", args.gpu, "free MiB", query("gpu=memory.free"), flush=True)
    os.execve(flags[0], flags, dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, **extra))


if __name__ == "__main__":
    main()
