"""Write a Kaggle job folder for one run of smallrl.py, ready for `kaggle kernels push -p <folder>`.

  python research/smallrl/kaggle_job.py OUT_FOLDER STAGE=sft
  python research/smallrl/kaggle_job.py OUT_FOLDER STAGE=rl ALGO=dapo REWARD=chexbert+radgraph SEED=0
  python research/smallrl/kaggle_job.py OUT_FOLDER STAGE=probe   (fp16_probe.py on the M0 spike's cached features)

Settings are KEY=VALUE pairs exported as environment variables before the library runs. An rl job attaches the sft
job's output (adapter + cached RAD-DINO features) as input.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER = "sumitjha57"
# The scorers were built for transformers 4.x (radgraph and f1chexbert call encode_plus, which 5.x removed).
PINS = ["transformers==4.57.6", "peft==0.18.1", "huggingface_hub<1.0", "f1chexbert==0.0.2", "radgraph==0.1.18",
        "pycocoevalcap"]


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50]


def main(out, *pairs):
    env = dict(p.split("=", 1) for p in pairs)
    env.setdefault("STAGE", "sft")
    decoder = env.get("DECODER", "Qwen/Qwen3-0.6B-Base")
    sft_kernel = f"{USER}/smallrl-sft-{slug(decoder.split('/')[-1])}"
    kernel = sft_kernel if env["STAGE"] == "sft" else \
        f"{USER}/smallrl-rl-{slug(env.get('ALGO', 'dapo'))}-{slug(env.get('REWARD', 'chexbert+radgraph'))}-s{env.get('SEED', '0')}"
    split = (HERE / "data" / "iu_r2gen_split.json").read_text()
    header = (
        "import json, os, subprocess, sys\n"
        f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *{PINS!r}], check=False)\n"
        f"os.environ.update({json.dumps(env)})\n"
        "os.environ['SPLIT_FILE'] = '/kaggle/working/iu_r2gen_split.json'\n"
        f"open(os.environ['SPLIT_FILE'], 'w').write({split!r})\n\n"
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    body = (HERE / "smallrl.py").read_text()
    if env["STAGE"] == "probe":   # fp16_probe.py runs itself once per decoder and precision, next to smallrl.py
        kernel = f"{USER}/smallrl-probe-t4"
        body = "".join(f"open('/kaggle/working/{n}', 'w').write({(HERE / n).read_text()!r})\n"
                       for n in ("smallrl.py", "fp16_probe.py"))
        body += ("import glob\nfeats = glob.glob('/kaggle/input/**/spike_feats.pt', recursive=True)[0]\n"
                 "subprocess.run([sys.executable, '/kaggle/working/fp16_probe.py', feats], check=False)\n")
    (out / "job.py").write_text(header + body)
    meta = {"id": kernel, "title": kernel.split("/")[1], "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": ["raddar/chest-xrays-indiana-university"], "competition_sources": [],
            "kernel_sources": {"sft": [], "probe": [f"{USER}/smallrl-m0-spike"]}.get(env["STAGE"], [sft_kernel])}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(kernel)


if __name__ == "__main__":
    main(*sys.argv[1:])
