"""Two matched 4-second continuations from B 100k and independent CPU evaluation."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


BASE = Path("runs/B_100k/step_100000.pt")
ARMS = {"ctc": 0.03, "control": 0.0}


def train_command(out, weight):
    return [
        sys.executable, "-u", "-m", "scripts.train", "--resume", str(BASE),
        "--data", "data/train/LibriTTS_R", "--min-train-seconds", "4",
        "--batch-size", "4", "--segment-seconds", "4", "--accum-steps", "1",
        "--steps", "103000", "--asr-weight", str(weight), "--out", str(out),
        "--val-data", "data/val", "--val-every", "500", "--val-clips", "16",
        "--log-every", "20", "--save-every", "1000", "--grad-clip", "1",
        "--device", "cuda", "--cudnn-benchmark", "--compile-transformers", "default",
        "--seed", "20261231", "--data-seed", "20261231",
    ]


def evaluate(out, checkpoint):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(Path("data/metrics/packages").resolve()))
    with (out / "metrics.log").open("a") as log:
        subprocess.run(
            [sys.executable, "-u", "-m", "scripts.score_codec", "--checkpoint", str(checkpoint),
             "--out", str(out / "extended"), "--tasks", "wer", "wer_extra", "quality", "abx_quick"],
            env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/wer01"))
    args = parser.parse_args()
    root = args.out
    for arm in ("baseline", *ARMS):
        if (root / arm).exists():
            parser.error(f"{root / arm} already exists. Choose a fresh output directory.")
    (root / "baseline").mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=1) as cpu:
        jobs = [cpu.submit(evaluate, root / "baseline", BASE)]
        for arm, weight in ARMS.items():
            out = root / arm
            out.mkdir()
            command = train_command(out, weight)
            print("Starting", *command, flush=True)
            with (out / "train.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            jobs.append(cpu.submit(evaluate, out, out / "last.pt"))
        print("GPU training complete. Finishing CPU evaluation.", flush=True)
        for job in jobs:
            job.result()
    scores = {}
    for arm in ("baseline", *ARMS):
        step = 100000 if arm == "baseline" else 103000
        scores[arm] = {}
        for task in ("wer", "wer_extra", "quality", "abx_quick"):
            path = root / arm / "extended" / f"{task}_{step:07d}.json"
            scores[arm][task] = json.loads(path.read_text())["metrics"]
    (root / "results.json").write_text(json.dumps(scores, indent=2) + "\n")
    print("Scores saved to", root / "results.json")


if __name__ == "__main__":
    main()
