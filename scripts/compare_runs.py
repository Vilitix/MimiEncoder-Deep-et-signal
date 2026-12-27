"""Write a Markdown comparison of two runs at matching validation steps."""

import argparse
import json
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read_run(root):
    events = EventAccumulator(str(root / "tb"), size_guidance={"scalars": 0}).Reload()
    reports = {}
    for path in (root / "validation" / "1.1kbps").glob("metrics_*.json"):
        report = json.loads(path.read_text())
        reports[report["step"]] = report
    return events, reports


def compare(baseline, experiment):
    a, b = read_run(baseline), read_run(experiment)
    common = sorted(a[1].keys() & b[1].keys())
    if not common:
        raise ValueError("No matching validation steps at 1.1 kbps")
    print(f"# {baseline.name} and {experiment.name}\n")
    print("G and D are median logged pre-clip norms over the preceding 250 updates. "
          "Quality and perplexity use the same held-out clips at 1.1 kbps.\n")
    print("| Step | Run | G | D | MR-STFT ↓ | Log-mel ↓ | STOI ↑ | ViSQOL ↑ | WavLM ↑ | Q0 PPL | Q7 PPL |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for step in common:
        if a[1][step]["clips"] != b[1][step]["clips"]:
            raise ValueError(f"Different validation panels at step {step}")
        for root, (events, reports) in ((baseline, a), (experiment, b)):
            values = []
            for tag in ("grad_norm/g", "grad_norm/d"):
                window = [x.value for x in events.Scalars(tag) if step - 250 < x.step <= step]
                values.append(f"{median(window):.2f}" if window else "—")
            metrics = reports[step]["metrics"]
            for key in ("mr_stft", "log_mel", "stoi", "visqol_moslqo", "wavlm_cosine",
                        "perplexity/q0", "perplexity/q7"):
                values.append(f"{metrics[key]:.3f}" if key in metrics else "—")
            print(f"| {step} | {root.name} | " + " | ".join(values) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.experiment)
