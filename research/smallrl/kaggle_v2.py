"""Build a Kaggle job folder for the v2 package, ready for `kaggle kernels push -p <folder>`.

    python research/smallrl/kaggle_v2.py /tmp/job-canary STAGE=canary MAX_STUDIES=64 RL_STEPS=2
    python research/smallrl/kaggle_v2.py /tmp/job-rl STAGE=rl ALGO=dapo REWARD=setdist+chexbert+radgraph SEED=0

The folder holds one `job.py` (every source file written at run time, then `python -m v2.entry`) and the
kernel metadata. An `rl` or `rft` job attaches the SFT job's output, because the RL stage starts from the SFT
adapter by design.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER = "sumitjha57"
DATASET = "raddar/chest-xrays-indiana-university"
# The clinical scorers call `encode_plus`, which transformers 5 removed; these pins were verified on 2026-12-09.
PINS = ["transformers==4.57.6", "peft==0.18.1", "huggingface_hub<1.0", "f1chexbert==0.0.2", "radgraph==0.1.18",
        "pycocoevalcap"]
SOURCES = ["smallrl.py"] + [f"v2/{name}" for name in
                            ("__init__.py", "config.py", "algos.py", "rewards.py", "scorers.py", "drivers.py",
                             "evals.py", "checks.py", "entry.py")]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def main(out, *pairs):
    env = dict(p.split("=", 1) for p in pairs)
    env.setdefault("STAGE", "canary")
    tag = env.get("TAG") or f"{env['STAGE']}-{env.get('ALGO', 'dapo')}".lower()
    kernel = f"{USER}/smallrl-v2-{slug(tag)}"
    sft_kernel = f"{USER}/smallrl-v2-sft-{slug(env.get('DECODER', 'qwen3-0.6b-base').split('/')[-1])}"
    split = (HERE / "data" / "iu_r2gen_split.json").read_text()

    header = [
        "import json, os, subprocess, sys",
        f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *{PINS!r}], check=False)",
        f"os.environ.update({json.dumps(env)})",
        "os.environ.setdefault('OUT_DIR', '/kaggle/working')",
        "os.environ['SPLIT_FILE'] = '/kaggle/working/iu_r2gen_split.json'",
        f"open(os.environ['SPLIT_FILE'], 'w').write({split!r})",
    ]
    for name in SOURCES:
        header.append(f"os.makedirs('/kaggle/working/{Path(name).parent}', exist_ok=True)")
        header.append(f"open('/kaggle/working/{name}', 'w').write({(HERE / name).read_text()!r})")
    header.append("sys.exit(subprocess.run([sys.executable, '-m', 'v2.entry'], cwd='/kaggle/working').returncode)")

    sources = []
    stage = env["STAGE"]
    if stage in {"rl", "rft"}:
        sources = [sft_kernel]
    # The title must resolve to the id, or Kaggle renames the kernel and the push lands somewhere else.
    meta = {"id": kernel, "title": kernel.split("/")[1], "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": sources}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.py").write_text("\n".join(header) + "\n")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(kernel)


if __name__ == "__main__":
    main(*sys.argv[1:])
