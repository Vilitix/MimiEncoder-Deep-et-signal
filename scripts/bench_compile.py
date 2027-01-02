"""Small CUDA forward/backward probe. Never runs an optimizer or writes a checkpoint."""
import argparse
import copy
import json
from statistics import median
from time import perf_counter

import torch

from mimi.losses import MultiScaleSTFTDiscriminator
from mimi.modules import ProjectedTransformer


def measure(step, iterations):
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(iterations):
        step()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000 / iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/B_100k/step_50000.pt")
    parser.add_argument("--mode", choices=["default", "max-autotune-no-cudagraphs", "disc", "disc-tuned"],
                        default="default")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.manual_seed(9)
    saved = torch.load(args.checkpoint, weights_only=False, mmap=True, map_location="cpu")
    cfg = saved["cfg"]
    batch = cfg.train.batch_size
    samples = int(cfg.sample_rate * cfg.train.segment_seconds)
    steps = {}
    if args.mode.startswith("disc"):
        # One of the five STFT scales. Use a fresh process for each cuDNN cache.
        torch.backends.cudnn.benchmark = args.mode == "disc-tuned"
        disc = MultiScaleSTFTDiscriminator(cfg.discriminator)
        disc.load_state_dict(saved["disc"])
        module = disc.discriminators[1].cuda()
        x = torch.randn(batch, 1, samples, device="cuda") * .1

        def run_disc():
            module.zero_grad(set_to_none=True)
            logits, _ = module(x)
            logits.mean().backward()

        steps[args.mode] = run_disc
    else:
        dim = cfg.seanet.dimension
        eager = ProjectedTransformer(dim, dim, cfg.transformer)
        prefix = "encoder_transformer."
        eager.load_state_dict({k[len(prefix):]: v for k, v in saved["model"].items() if k.startswith(prefix)})
        eager.cuda()
        x = torch.randn(batch, dim, samples // cfg.seanet.hop_length, device="cuda", requires_grad=True)
        grad = torch.randn_like(x)
        compiled = copy.deepcopy(eager)
        compiled.compile(fullgraph=True, dynamic=False, mode=args.mode)

        def run(model):
            model.zero_grad(set_to_none=True)
            x.grad = None
            y = model(x)
            y.backward(grad)
            return y.detach()

        steps["eager"] = lambda: run(eager)
        steps[args.mode] = lambda: run(compiled)

    result = {"shape": list(x.shape), "mode": args.mode, "torch": torch.__version__}
    for key, step in steps.items():
        result[key + "_first_ms"] = measure(step, 1)
        measure(step, 3)
    if not args.mode.startswith("disc"):
        ref = run(eager)
        dx = x.grad
        actual = run(compiled)
        def relative(a, b):
            return ((a - b).norm() / a.norm().clamp_min(1e-8)).item()
        result["output_rel_l2"] = relative(ref, actual)
        result["input_grad_rel_l2"] = relative(dx, x.grad)
        result["max_param_grad_rel_l2"] = max(relative(a.grad, b.grad)
                                                for a, b in zip(eager.parameters(), compiled.parameters()))
        if not all(result[k] < .001 for k in result if k.endswith("_rel_l2")):
            raise RuntimeError(f"FP32 mismatch {result}")
    elif not all(p.grad.isfinite().all() for p in module.parameters()):
        raise RuntimeError("Nonfinite discriminator gradient")
    rounds = {key: [] for key in steps}
    for i in range(8):
        for key in (reversed(steps) if i % 2 else steps):
            rounds[key].append(round(measure(steps[key], 8), 3))
    result["rounds_ms"] = rounds
    result["median_ms"] = {k: median(v) for k, v in rounds.items()}
    result["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
