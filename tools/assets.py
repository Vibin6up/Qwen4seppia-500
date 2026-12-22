"""Fetch pinned inputs and reconstruct the projection table. No GPU required."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "assets"
TARGET = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd682459a960efb39c685a03179c0d7d146/"
DRAFT = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/"
SCORES = "https://github.com/Vibin6up/Qwen4seppia-500/releases/download/tune28-v1/"
ROWS = "rows.f16"
FILES = {
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "mmproj-F16.gguf": "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6",
    "dflash2/config.json": "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    "dflash2/model.safetensors": "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    "soft.bin": "e3bef05a70812b391e128fde5240c8a631d84bdc07b9d040b170f89a79cfec8d",
    "full.bin": "5f689d254d1ea1478ceb4a6156975fba39ec362146d7035b8e533444d0623577",
    "rows.f16": "70053f9667a8671732e17bf770e4204e0ef82fb93bab3ece5a90caaa7f7171c7",
}
SHARDS = [name for name in FILES if name.startswith("UD-IQ4_XS/")]


def verify(path, name):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != FILES[name]:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    print("Verified", name, flush=True)


def source(name):
    if name in ("soft.bin", "full.bin"):
        return SCORES + name
    if name.startswith("dflash2/"):
        return DRAFT + name.split("/")[-1]
    return TARGET + name


def ensure(name, fetch):
    dest = ROOT / name
    if dest.exists():
        verify(dest, name)
        return
    if not fetch:
        raise FileNotFoundError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a fully verified file. Never silently replace existing inputs.
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        tmp = Path(stage) / "payload"
        if name == ROWS:
            from rows import derive
            derive([ROOT / s for s in SHARDS], tmp)
        else:
            subprocess.run(["curl", "--fail", "--location", "--proto", "=https",
                            "--proto-redir", "=https", "--retry", "2", "--output",
                            str(tmp), source(name)], check=True)
        verify(tmp, name)
        os.link(tmp, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "verify", "derive", "scores"])
    parser.add_argument("--stock", action="store_true", help="Skip learned scores and rows")
    args = parser.parse_args()
    if args.action == "derive":
        for name in SHARDS:
            ensure(name, False)
        ensure(ROWS, True)
    elif args.action == "scores":
        for name in ("soft.bin", "full.bin"):
            ensure(name, True)
    else:
        for name in FILES:
            if args.stock and name in ("soft.bin", "full.bin", ROWS):
                continue
            ensure(name, args.action == "fetch")
