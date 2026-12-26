"""Report framework agreement for the explicit-state model."""
import csv
import json
from pathlib import Path
import argparse

import numpy as np


def compare(left, right):
    def read_loss(path):
        with (path / "train.csv").open(newline="") as handle:
            return np.array([float(row["train_loss"]) for row in csv.DictReader(handle)])

    def compare_logits(filename):
        a, b = np.load(left / filename), np.load(right / filename)
        return {"count": len(a), "max_abs_delta": float(np.max(np.abs(a - b))),
                "mean_abs_delta": float(np.mean(np.abs(a - b))),
                "class_agreement": float(np.mean(a.argmax(1) == b.argmax(1)))}

    losses = read_loss(left), read_loss(right)
    return {"initial": compare_logits("initial_logits.npy"),
            "trained": compare_logits("test_logits.npy"),
            "max_epoch_loss_delta": float(np.max(np.abs(losses[0] - losses[1])))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jittor", type=Path, default=Path("results/jittor-state"))
    p.add_argument("--torch", type=Path, default=Path("results/pytorch-state"))
    a = p.parse_args()
    print(json.dumps(compare(a.jittor, a.torch), indent=2))
