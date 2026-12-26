"""Evaluate on the official held-out subset, with no optimization."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from engine import accuracy, build, infer, load_weights, paired, probabilities


def evaluate(run, path, manifest_path):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    backend, mode = cfg["backend"], cfg["mode"]
    lib, _, model, tensor, array = build(backend, mode, cfg["seed"])
    load_weights(lib, model, tensor, run / "weights.npz", backend)
    with np.load(path) as data:
        pixels, states = data["test_x"], data["test_s"]
    x, state, goal, action = paired(pixels, states)
    # Warm up this exact sequence of shapes and materialize results before timing.
    logits = infer(lib, model, tensor, array, x, goal)
    timings = []
    for _ in range(5):
        start = perf_counter()
        infer(lib, model, tensor, array, x, goal)
        timings.append(perf_counter() - start)
    luminance = np.rint(pixels.astype("float32") @ np.array([.299, .587, .114], np.float32))
    gray = np.repeat(luminance.astype(np.uint8)[..., None], 3, axis=3)
    gray_x, *_ = paired(gray, states)
    gray_result = infer(lib, model, tensor, array, gray_x, goal)
    result = {
        "test_regions": len(pixels), "test_instructions": len(x),
        "clean": accuracy(logits, state, goal, action, mode),
        "grayscale": accuracy(gray_result, state, goal, action, mode),
        "timing": {"batch": 64, "repeats_seconds": timings,
                   "median_ms_per_instruction": 1000 * float(np.median(timings)) / len(x)},
    }
    np.save(run / "test_logits.npy", logits)
    (run / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    records = json.loads(manifest_path.read_text(encoding="utf-8"))["test"]
    pr = probabilities(logits)
    columns = ("region", "image", "feature", "instruction", "current", "target",
               "actual_action", "predicted_action", "predicted_state", "confidence")
    with (run / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i, (m, target, truth, pred) in enumerate(zip(
                (m for m in records for _ in range(2)), goal, action, logits.argmax(axis=1))):
            ui = m["instructions"][0 if truth else 1]
            writer.writerow([i // 2, m["image"], m["feature"], ui, m["state"], int(target),
                             int(truth), int(pred != target) if mode == "state" else int(pred),
                             int(pred) if mode == "state" else "", round(float(pr[i, pred]), 7)])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/benchmark.npz"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    a = p.parse_args()
    evaluate(a.run, a.data, a.manifest)
