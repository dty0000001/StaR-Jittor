"""Show both intents for one held-out toggle, using saved Jittor weights."""
import argparse
import json
from pathlib import Path

import numpy as np

from engine import build, infer, load_weights, paired, probabilities


def demo(data, run, index):
    manifest = json.loads(data.with_name("manifest.json").read_text(encoding="utf-8"))
    with np.load(data) as f:
        pixels, labels = f["test_x"], f["test_s"]
    if not 0 <= index < len(labels):
        raise SystemExit(f"--index must be between 0 and {len(labels) - 1}")
    lib, _, model, tensor, array = build("jittor", "state", 2026)
    load_weights(lib, model, tensor, run / "weights.npz", "jittor")
    x, state, goal, action = paired(pixels[index:index + 1], labels[index:index + 1])
    scores = probabilities(infer(lib, model, tensor, array, x, goal))
    pred = scores.argmax(axis=1)
    sample = manifest["test"][index]
    print("Image:", sample["image"], "region:", sample["box"])
    print(f"Current state: labeled={state[0]}, predicted={pred[0]}, P(on)={scores[0, 1]:.4f}")
    names = ["COMPLETE", "CLICK"]
    for i, g in enumerate(goal):
        text = sample["instructions"][0 if action[i] else 1]
        print(text, f"| goal={int(g)} | prediction={names[int(pred[i] != g)]}",
              f"| label={names[action[i]]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--data", type=Path, default=Path("data/benchmark.npz"))
    p.add_argument("--run", type=Path, default=Path("results/jittor-state"))
    a = p.parse_args()
    demo(a.data, a.run, a.index)
