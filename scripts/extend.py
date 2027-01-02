"""Matched 5k continuations, followed by 63k more updates for the winner."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean

import torch

from scripts.search import RATE, read_metrics, score

ROOT = Path("runs/extension01")
BASE = Path("runs/B_100k")
TRIALS = {50000: "A_from_50k", 100000: "B_from_100k"}
PYTHON = [sys.executable, "-u", "-m"]
WINNER_BUDGET = 68000
DECAY = 13000


def train_args(start, budget, completed):
    directory = ROOT / TRIALS[start]
    checkpoint = directory / "last.pt" if completed else BASE / f"step_{start}.pt"
    restart = start == 100000
    seed = str(20261230 + completed)
    return [
        "--data", "data/train", "--mix-data", "data/extension/train", "--val-data", "data/val",
        "--resume", str(checkpoint), "--out", str(directory), "--device", "cuda",
        "--cudnn-benchmark", "--compile-transformers", "default",
        "--steps", str(start + budget), "--schedule-steps", str(start + WINNER_BUDGET),
        "--warmup-after", str(start), "--warmup-steps", "2000" if restart else "0",
        "--warmup-start-factor", "0.2", "--decay-steps", str(DECAY), "--min-lr-factor", "0.1",
        "--lr", "0.0002" if restart else "0.0004", "--disc-lr", "0.0004" if restart else "0.0008",
        "--log-every", "20", "--save-every", "1000", "--val-every", "500", "--val-clips", "16",
        "--grad-clip", "1", "--seed", seed, "--data-seed", seed,
        "--keep-step", str(start + 5000), "--keep-step", str(start + WINNER_BUDGET - DECAY),
        "--keep-step", str(start + WINNER_BUDGET),
    ]


def evaluate(checkpoint, out, step, confirmation=False):
    if not (out / RATE / f"metrics_{step:07d}.json").exists():
        opts = (["--val-clips", "64", "--exclude", str(BASE / RATE / "metrics_0100000.json")]
                if confirmation else ["--val-data", "data/extension/val"])
        subprocess.run([*PYTHON, "scripts.evaluate_kyutai", "--device", "cuda",
                        "--checkpoint", str(checkpoint), "--out", str(out), *opts], check=True)
    return read_metrics(out, step)


def stage_commands(start, budget, completed):
    # Mirror the 1k checkpoint restart in both pilots, including worker and crop seeds.
    if completed < 1000 and budget > 1000:
        yield train_args(start, 1000, completed)
        completed = 1000
    yield train_args(start, budget, completed)


def run_stage(start, budget):
    directory = ROOT / TRIALS[start]
    directory.mkdir(exist_ok=True)
    last = directory / "last.pt"
    target = start + budget
    if (directory / f"step_{target}.pt").exists():
        return
    step = torch.load(last, mmap=True, weights_only=False, map_location="cpu")["step"] if last.exists() else start
    if not start <= step < target:
        raise RuntimeError(f"Unexpected update {step} for {directory}")
    if shutil.disk_usage(ROOT).free < 4 * 2**30:
        raise RuntimeError("Insufficient checkpoint space")
    print(f"Training {directory} from {step} to {target}", flush=True)
    watch_start = step if start < step < start + 5000 else step + 1
    with (directory / "metrics.log").open("a") as log:
        watcher = subprocess.Popen(
            [*PYTHON, "scripts.watch_metrics", "--run", str(directory), "--start", str(watch_start),
             "--until", str(target), *(["--score-final"] if budget == WINNER_BUDGET else [])],
            stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(Path("data/metrics/packages").resolve())))
    try:
        with (directory / "train.log").open("a") as log:
            for args in stage_commands(start, budget, step - start):
                cmd = [*PYTHON, "scripts.train", *args]
                print(" ".join(cmd), file=log, flush=True)
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                saved_step = torch.load(last, mmap=True, weights_only=False, map_location="cpu")["step"]
                if saved_step != int(args[args.index("--steps") + 1]):
                    raise RuntimeError(f"Unexpected checkpoint {last} at {saved_step}.")
    except BaseException:
        watcher.terminate()
        raise
    print(f"Training reached {target}.", flush=True)
    return watcher


def main():
    if not Path("data/extension/manifest.json").exists():
        raise RuntimeError("Prepare extension data first")
    ROOT.mkdir(exist_ok=True, parents=True)
    old_panel = read_metrics(BASE, 100000)["clips"]
    new_panel = evaluate(BASE / "step_100000.pt", ROOT / "baseline_100000", 100000)["clips"]
    results, watchers = {}, {}
    for start, name in TRIALS.items():
        directory, step = ROOT / name, start + 5000
        watchers[start] = run_stage(start, 5000)
        new = evaluate(directory / f"step_{step}.pt", directory / "emilia", step)
        old_score = mean(score(read_metrics(directory, step - delta), old_panel) for delta in (1000, 500, 0))
        new_score = score(new, new_panel)
        results[start] = dict(trial=name, original=old_score, emilia=new_score, score=(old_score + new_score)/2)
        print(results[start], flush=True)

    winner = max(results, key=lambda x: results[x]["score"])
    pre_decay = winner + WINNER_BUDGET - DECAY
    selection = dict(winner=TRIALS[winner], trials=results, final_step=winner + WINNER_BUDGET,
                     pre_decay_checkpoint=str(ROOT / TRIALS[winner] / f"step_{pre_decay}.pt"))
    (ROOT / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"Selected {TRIALS[winner]}", flush=True)
    for start, watcher in watchers.items():
        if watcher and watcher.wait():
            print(f"Check auxiliary metrics for {TRIALS[start]}", flush=True)
    watcher = run_stage(winner, WINNER_BUDGET)
    directory = ROOT / TRIALS[winner]
    end = winner + WINNER_BUDGET
    final = directory / f"step_{end}.pt"
    evaluate(final, directory / "emilia", end)
    evaluate(final, directory / "confirmation", end, confirmation=True)
    print(f"Final checkpoint {final}. Finishing CPU metrics.", flush=True)
    if watcher and watcher.wait():
        raise RuntimeError("Check final auxiliary metrics log")
    print("Complete.", flush=True)


if __name__ == "__main__":
    main()
