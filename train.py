"""Train a direct-action or explicit-state model with a shared data protocol."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from engine import build, paired, save_weights


def train(args):
    lib, nn, model, tensor, array = build(args.backend, args.mode, args.seed)
    with np.load(args.data) as data:
        x, state, goal, action = paired(data["train_x"], data["train_s"])
    labels = state if args.mode == "state" else action
    if args.backend == "jittor":
        optimizer = nn.SGD(model.parameters(), lr=args.lr, momentum=.9)
    else:
        optimizer = lib.optim.SGD(model.parameters(), lr=args.lr, momentum=.9)
    rng = np.random.default_rng(args.seed + 100)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.backend} {lib.__version__}, Python {platform.python_version()}, CPU",
          f"mode={args.mode}, n={len(x)}, seed={args.seed}", flush=True)
    with lib.no_grad():
        np.save(args.out / "initial_logits.npy", array(model(tensor(x[:64]), tensor(goal[:64]))))
    log = []
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        order = rng.permutation(len(x))
        total_loss = 0.0
        for i in range(0, len(x), args.batch):
            idx = order[i:i + args.batch]
            inputs, goals, target = tensor(x[idx]), tensor(goal[idx]), tensor(labels[idx])
            if args.backend == "pytorch":
                optimizer.zero_grad(set_to_none=True)
            loss = nn.cross_entropy_loss(model(inputs, goals), target) if args.backend == "jittor" \
                else nn.functional.cross_entropy(model(inputs, goals), target)
            if args.backend == "jittor":
                optimizer.step(loss)
            else:
                loss.backward()
                optimizer.step()
            total_loss += float(array(loss).item()) * len(idx)
        row = {"epoch": epoch, "train_loss": total_loss / len(x), "seconds": perf_counter() - start}
        log.append(row)
        print(f"epoch={epoch:02d} loss={row['train_loss']:.7f} time={row['seconds']:.3f}s", flush=True)
        with (args.out / "train.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=row)
            writer.writeheader()
            writer.writerows(log)
    save_weights(model, array, args.out / "weights.npz")
    (args.out / "config.json").write_text(json.dumps({
        "backend": args.backend, "version": lib.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "mode": args.mode, "seed": args.seed,
        "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "momentum": .9,
        "train_instructions": len(x)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["jittor", "pytorch"], required=True)
    p.add_argument("--mode", choices=["state", "direct"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/benchmark.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=.0125)
    train(p.parse_args())
