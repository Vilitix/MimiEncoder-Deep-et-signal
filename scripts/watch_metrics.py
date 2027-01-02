"""Follow atomically replaced last.pt files without changing or restarting the trainer."""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from scripts.listening import build_page


def schedule(step, final_step=None):
    if step <= 0 or step % 1000:
        return []
    if step % 5000 and step != final_step:
        return ["mosnet"]
    jobs = ["quality", "wer", "abx_quick"]
    if step % 25000 == 0 or step == final_step:
        jobs.extend(["listening", "confirmation", "abx_full"])
    return jobs


def capture(checkpoint, out, start):
    # The trainer replaces last.pt atomically. Keep only the EMA while scoring so
    # a slow evaluation cannot retain the old optimizer and discriminator states.
    saved = torch.load(checkpoint, weights_only=False, mmap=True, map_location="cpu")
    step = saved["step"]
    tasks = schedule(step)
    if step >= start and tasks:
        path = out / f".pending_ema_{step:07d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save({k: saved[k] for k in ("cfg", "step", "ema")}, tmp)
        tmp.replace(path)
    return step


def process(path, out, official, tasks):
    command = [sys.executable, "-u", "-m", "scripts.score_codec",
               "--checkpoint", str(path), "--out", str(out), "--tasks", *tasks]
    result = subprocess.run(command)
    if result.returncode:
        print(f"Scoring failed on {path}, retrying unfinished tasks", flush=True)
        return False
    if "listening" in tasks:
        build_page(out, official)
    if "abx_full" in tasks and (official / "abx_quick_0000000.json").exists():
        if not (official / "abx_full_0000000.json").exists():
            subprocess.run([sys.executable, "-u", "-m", "scripts.score_codec", "--kyutai",
                            "--out", str(official), "--tasks", "abx_full"], check=True)
    return True


def watch(run, start, until, official, worker, score_final=False):
    out = run / "extended"
    out.mkdir(exist_ok=True, parents=True)
    checkpoint = run / "last.pt"
    previous, step = None, 0
    attempts = {}
    job = None
    while True:
        if checkpoint.exists():
            stamp = checkpoint.stat().st_mtime_ns
            if stamp != previous:
                step = capture(checkpoint, out, start)
                previous = stamp
                print(f"Observed step {step}", flush=True)
        if job is not None:
            if not job.done():
                time.sleep(10)
                continue
            if not job.result():
                attempts[current] = attempts.get(current, 0) + 1
            job = None
        # Run short probes first, including newly arrived snapshots during full ABX.
        pending = []
        for path in sorted(out.glob(".pending_ema_*.pt")):
            n = int(path.stem.split("_")[-1])
            tasks = [task for task in schedule(n, until if score_final else None)
                     if not (out / f"{task}_{n:07d}.json").exists()]
            if not schedule(n):
                raise ValueError(f"Unrecognized snapshot {path}")
            if not tasks:
                path.unlink()
                continue
            if attempts.get(n, 0) < 3:
                pending.append((tasks == ["abx_full"], n, path, tasks))
        if pending:
            full_only, n, path, tasks = min(pending)
            selected = tasks if full_only else [t for t in tasks if t != "abx_full"]
            current = n
            job = worker.submit(process, path, out, official, selected)
            continue
        if step >= until:
            if list(out.glob(".pending_ema_*.pt")):
                raise RuntimeError("Some evaluations failed. Check the log and retry the saved EMAs.")
            return
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1000)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--score-final", action="store_true", help="run full metrics at the final 1k checkpoint")
    parser.add_argument("--official", type=Path, default=Path("runs/kyutai/extended"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=1) as worker:
        watch(args.run, args.start, args.until, args.official, worker, args.score_final)


if __name__ == "__main__":
    main()
