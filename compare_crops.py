"""Compare locally cropped and wider crops on the same benchmark regions."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def paired_predictions(run, expected):
    with (run / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) * 2:
        raise ValueError("Prediction count does not match the paired manifest")
    decisions = []
    for index, metadata in enumerate(expected):
        pair = rows[2 * index:2 * index + 2]
        expected_actions = [int(metadata["state"] != goal) for goal in (0, 1)]
        for goal, row in enumerate(pair):
            if (int(row["region"]) != index or row["image"] != metadata["image"]
                    or int(row["current"]) != metadata["state"]
                    or int(row["target"]) != goal
                    or int(row["actual_action"]) != expected_actions[goal]):
                raise ValueError(f"Prediction metadata differs at region {index}")
        decisions.append((all(row["actual_action"] == row["predicted_action"] for row in pair),
                          float(pair[0]["confidence"])))
    return decisions


def rejection_stats(predictions):
    stats = []
    for threshold in (.5, .75, .9):
        accepted = [correct for correct, score in predictions if score >= threshold]
        stats.append({"threshold": threshold, "accepted_regions": len(accepted),
                      "correct_accepted": sum(accepted), "total_regions": len(predictions)})
    return stats


def compare(results, data, suffix=""):
    local = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    wider = json.loads((data / "context" / "manifest.json").read_text(encoding="utf-8"))
    for key in ("revision", "archive_prefix_images"):
        if local[key] != wider[key]:
            raise ValueError(f"Dataset {key} differs")
    for split in ("train", "test"):
        def keys(manifest, box):
            return [(x["image"], x["rgb_sha256"], x[box], x["state"], x["target"])
                    for x in manifest[split]]
        if keys(local, "box") != keys(wider, "local_box"):
            raise ValueError(f"{split} regions differ")
    report = {"train_regions": len(local["train"]), "test_regions": len(local["test"]),
              "backends": {}}
    for framework in ("jittor", "pytorch"):
        base, context = (results / f"{framework}-{variant}{suffix}" for variant in ("state", "context"))
        predictions = [paired_predictions(run, local["test"]) for run in (base, context)]
        decisions = [[correct for correct, _ in run] for run in predictions]
        transitions = Counter(zip(*decisions))
        groups = {}
        for branch, (key, run) in enumerate((("local", base), ("context", context))):
            stats = json.loads((run / "test.json").read_text(encoding="utf-8"))
            with (run / "train.csv").open(newline="") as stream:
                epochs = list(csv.DictReader(stream))
            groups[key] = {
                "clean": stats["clean"], "grayscale": stats["grayscale"],
                "timing": stats["timing"], "final_train_loss": float(epochs[-1]["train_loss"]),
                "case_pair_correct": {str(i): decisions[branch][i] for i in (19, 557)},
                "selective": rejection_stats(predictions[branch]),
            }
        report["backends"][framework] = {
            **groups, "fixed": transitions[False, True], "regressed": transitions[True, False],
            "both_correct": transitions[True, True], "both_wrong": transitions[False, False],
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--run-suffix", default="", help="For example: -seed2027")
    a = p.parse_args()
    print(json.dumps(compare(a.results, a.data, a.run_suffix), indent=2))
