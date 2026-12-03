"""Measure small OpenWebText runs on CPU using the neighboring A1 Transformer."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def batches(arr, count, batch, length, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        starts = rng.integers(len(arr) - length, size=batch)
        window = torch.from_numpy(arr[starts[:, None] + np.arange(length + 1)].astype("int64"))
        yield window[:, :-1], window[:, 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basics-root", type=Path, default=Path("../assignment1-basics"))
    parser.add_argument("--output", type=Path, default=Path("results/local_pilot.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.basics_root.resolve()))
    from cs336_basics.transformer import TransformerLM

    torch.set_num_threads(4)
    data = args.basics_root / "data" / "tokens"
    train, valid = (np.load(data / f"openwebtext_{split}.npy", mmap_mode="r") for split in ("train", "valid"))
    batch, length, vocab = 4, 32, 32_000
    validation = list(batches(valid, 8, batch, length, seed=3361))
    observations = []
    for width, depth in ((32, 1), (48, 2), (64, 3)):
        for steps in (8, 24, 48):
            for peak_lr in (.001, .003):
                torch.manual_seed(336)
                model = TransformerLM(vocab, length, width, depth, width // 16, d_ff=3 * width)
                opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(.9, .95), weight_decay=.01)
                start = time.perf_counter()
                for step, (x, y) in enumerate(batches(train, steps, batch, length, seed=3360)):
                    # The local pilot decays from peak to 10% without warmup.
                    phase = step / (steps - 1)
                    opt.param_groups[0]["lr"] = peak_lr * (.1 + .45 * (1 + math.cos(math.pi * phase)))
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(model(x).flatten(0, 1), y.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                with torch.no_grad():
                    loss = np.mean([F.cross_entropy(model(x).flatten(0, 1), y.reshape(-1)).item()
                                    for x, y in validation])
                observations.append(dict(width=width, layers=depth, lr=peak_lr,
                                         tokens=steps * batch * length, seconds=time.perf_counter() - start,
                                         loss=loss, actual_parameters=sum(p.numel() for p in model.parameters())))
                print(f"{width=} {depth=} {steps=} {peak_lr=} loss={loss:.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(platform="local CPU", seq_len=length, batch_size=batch,
        vocab_size=vocab, validation_tokens=batch * length * len(validation), runs=observations), indent=2) + "\n")


if __name__ == "__main__":
    main()
