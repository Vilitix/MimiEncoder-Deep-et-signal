"""One local successive-halving bracket. Budget units are eight 2 s crops."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Trial:
    name: str
    lr: float
    disc_lr: float = 8e-4
    accum: int = 1


TRIALS = [
    Trial("A_reference", 8e-4),
    Trial("B_low_g", 4e-4),
    Trial("C_high_g", 1e-3),
    Trial("D_highest_g", 1.6e-3),
    Trial("E_low_d", 8e-4, 4e-4),
]
RATE = "validation/1.1kbps"
OFFICIAL = Path("runs/kyutai") / RATE / "metrics_0000000.json"


def training_args(trial, budget, directory, start):
    k = trial.accum
    args = [
        "--data", "data/train", "--val-data", "data/val", "--out", str(directory),
        "--device", "cuda", "--seed", str(start), "--data-seed", str(start),
        "--batch-size", "8", "--segment-seconds", "2", "--grad-clip", "1",
        "--accum-steps", str(k), "--lr", str(trial.lr), "--disc-lr", str(trial.disc_lr),
        "--warmup-steps", str(1000 // k), "--schedule-steps", str(100000 // k),
        "--decay-steps", str(20000 // k), "--steps", str(budget // k),
        "--log-every", str(20 // k), "--save-every", str(1000 // k),
        "--val-every", str(500 // k), "--val-clips", "16",
    ]
    if (directory / "last.pt").exists():
        args += ["--resume", str(directory / "last.pt")]
    return args


def score(report, clips):
    if report["clips"] != clips or report["bitrate_kbps"] != 1.1:
        raise ValueError("Validation panel or bitrate mismatch")
    m = report["metrics"]
    if m["stoi_clips"] != len(clips) or m["visqol_moslqo_clips"] != len(clips):
        raise ValueError("Incomplete speech scores")
    value = (m["stoi"] + (m["visqol_moslqo"] - 1) / 4) / 2
    if not math.isfinite(value):
        raise ValueError("Invalid quality score")
    return value


def read_metrics(directory, step):
    return json.loads((directory / RATE / f"metrics_{step:07d}.json").read_text())


def trial_score(directory, trial, budget, clips):
    reports = [read_metrics(directory, s // trial.accum) for s in (budget - 1000, budget - 500, budget)]
    return mean(score(r, clips) for r in reports), reports[-1]


def table(rows):
    lines = ["| Run | Step | STOI | ViSQOL | WavLM | MR-STFT | Log-mel | Q7 PPL | Selection score |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, report, rank in rows:
        m = report["metrics"]
        values = [f"{m[k]:.3f}" for k in ("stoi", "visqol_moslqo", "wavlm_cosine",
                                          "mr_stft", "log_mel", "perplexity/q7")]
        lines.append(f"| {name} | {report['step']} | " + " | ".join(values) + f" | {rank} |")
    return "\n".join(lines)


def search(root):
    official = json.loads(OFFICIAL.read_text())
    clips = official["clips"]
    score(official, clips)
    if len(clips) != 16:
        raise ValueError("Run scripts.evaluate_kyutai with the default panel first")
    root.mkdir(exist_ok=True, parents=True)
    summary = ["# Mimi search at 1.1 kbps", "Last validation values per stage. "
               "Selection averages the last three scores. Kyutai is excluded from selection."]
    history = [("Kyutai", official, "—")]
    for name, step in (("debug01", 5000), ("wsd01", 5804), ("wsd02", 1000)):
        if (Path("runs") / name / RATE / f"metrics_{step:07d}.json").exists():
            report = read_metrics(Path("runs") / name, step)
            score(report, clips)
            history.append((name, report, "—"))
    summary.append(table(history))

    def publish(status):
        temp = root / "summary.tmp"
        temp.write_text("\n\n".join(summary + [status]) + "\n")
        temp.replace(root / "summary.md")
        print(status, flush=True)

    def evaluate(trial, budget, start):
        directory = root / trial.name
        directory.mkdir(exist_ok=True)
        done = directory / f"done_{budget}.json"
        failed = directory / f"failed_{budget}.txt"
        if failed.exists():
            return None
        if not done.exists():
            if shutil.disk_usage(root).free < 4 * 2**30:
                raise RuntimeError("Less than 4 GiB free before checkpointing")
            cmd = [sys.executable, "-u", "-m", "scripts.train", *training_args(trial, budget, directory, start)]
            publish(f"Running {trial.name} to {budget // trial.accum} updates ({budget * 16 / 3600:.2f} h of audio).")
            log = directory / "train.log"
            before = time.monotonic()
            with log.open("a") as out:
                print(" ".join(cmd), file=out, flush=True)
                result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
            if result.returncode:
                tail = log.read_text()[-3000:]
                if "non-finite" in tail.lower() or "nonfinite" in tail.lower():
                    failed.write_text(tail)
                    return None
                raise RuntimeError(f"Trial failed, inspect {log}")
            value, report = trial_score(directory, trial, budget, clips)
            done.write_text(json.dumps({"score": value, "elapsed_s": time.monotonic() - before,
                                        "budget": budget, "trial": vars(trial)}, indent=2))
        value, report = trial_score(directory, trial, budget, clips)
        return value, trial, report

    def stage(title, candidates, budget, start):
        results = []
        for trial in candidates:
            result = evaluate(trial, budget, start)
            if result is None:
                summary.append(f"{trial.name} stopped on non-finite values at budget {budget}.")
                continue
            results.append(result)
            publish(f"Completed {trial.name} at budget {budget}. Score {result[0]:.4f}.")
        results.sort(key=lambda r: r[0], reverse=True)
        if not results:
            raise RuntimeError("No viable candidates")
        summary.extend([f"## {title}", table([(t.name, r, f"{s:.4f}") for s, t, r in results])])
        publish(f"Leading candidate for {title} is {results[0][1].name}.")
        return results

    rates = stage("Learning rates", TRIALS, 5000, 0)
    best = rates[0][1]
    variants = [replace(best, name=f"{best.name}_acc{k}", accum=k) for k in (2, 4)]
    all_trials = stage("Equal audio at 22.22 hours", [r[1] for r in rates] + variants, 5000, 0)
    survivors = stage("Equal audio at 44.44 hours", [r[1] for r in all_trials[:3]], 10000, 5000)
    finalists = stage("Equal audio at 111.11 hours", [r[1] for r in survivors[:2]], 25000, 10000)

    panel = None
    rows = []
    for name, step in [("kyutai", 0)] + [(t.name, r["step"]) for _, t, r in finalists]:
        publish(f"Scoring {name} on 64 additional development clips.")
        directory = root / "confirmation" / name
        cmd = [sys.executable, "-m", "scripts.evaluate_kyutai", "--exclude", str(OFFICIAL),
               "--val-clips", "64", "--out", str(directory)]
        if step:
            cmd += ["--checkpoint", str(root / name / "last.pt")]
        subprocess.run(cmd, check=True)
        report = read_metrics(directory, step)
        if panel is None:
            panel = report["clips"]
            if len(panel) != 64 or set(panel).intersection(clips):
                raise ValueError("Invalid confirmation panel")
        score(report, panel)
        rows.append((name, report, "—"))
    summary.extend(["## Confirmation on 64 separate clips", table(rows)])
    publish(f"Complete. Selected by the original panel: {finalists[0][1].name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/search01"))
    search(parser.parse_args().out)
