"""Evaluate PyTorch weights in Jittor and compare the saved PyTorch logits."""
import argparse
import json
from pathlib import Path

import numpy as np

from engine import build, infer, load_weights, paired


def main(args):
    lib, _, model, tensor, array = build("jittor", "state", 2026)
    load_weights(lib, model, tensor, args.torch / "weights.npz", "jittor")
    with np.load(args.data) as data:
        x, _, goals, _ = paired(data["test_x"], data["test_s"])
    actual = infer(lib, model, tensor, array, x, goals)
    expected = np.load(args.torch / "test_logits.npy")
    delta = np.abs(actual - expected)
    report = {
        "test_instructions": len(x),
        "max_abs_logit_delta": float(delta.max()),
        "mean_abs_logit_delta": float(delta.mean()),
        "class_agreement": float(np.mean(actual.argmax(1) == expected.argmax(1))),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/benchmark.npz"))
    parser.add_argument("--torch", type=Path, default=Path("results/pytorch-state"))
    main(parser.parse_args())
