"""Make a small, deterministic benchmark from the authors' public archive."""
import argparse
import hashlib
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

REV = "34c5948d1cc25a92a654930f68aa90c22e8621e2"
SIZE = (48, 24)
CROP_FRACTIONS = {"local": (.12, .065), "context": (.30, .09)}
STATE = {"Disabled": 0, "Enabled": 1}


def episode(name):
    return re.sub(r"_step_\d+\.[^.]+$", "", name)


def crop_box(px, py, width, height, fractions):
    rx, ry = (round(width * f) for f in fractions)
    return (max(0, round(px) - rx), max(0, round(py) - ry),
            min(width, round(px) + rx), min(height, round(py) + ry))


def prepare(raw, out, limit, crop_profile="local"):
    records = {}
    for split in ("train", "test"):
        rows = json.loads((raw / f"{split}.json").read_text(encoding="utf-8"))
        for row in rows:
            name = Path(row["images"][0]).name
            records.setdefault(name, []).append((split, row))
    # Disjoint episodes and exact screenshot hashes across the selected splits.
    test_episodes = {episode(name) for name, rows in records.items()
                     if any(split == "test" for split, _ in rows)}
    samples = {"train": [], "test": []}
    skipped = Counter()
    used_images = 0
    with tarfile.open(raw / "images.tar.gz", mode="r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or not name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            used_images += 1
            rows = records.get(name, [])
            if rows:
                data = archive.extractfile(member).read()
                source = Image.open(io.BytesIO(data)).convert("RGB")
                digest = hashlib.sha256(source.tobytes()).hexdigest()
                width, height = source.size
                for split, row in rows:
                    if split == "train" and episode(name) in test_episodes:
                        skipped["test_episode"] += 1
                        continue
                    if "rawClickCoordinate" in row:
                        px, py = row["rawClickCoordinate"]
                    elif "clickCoordinate" in row:
                        cx, cy = row["clickCoordinate"]
                        px, py = cx * width / 1000, cy * height / 1000
                    else:
                        x1, y1, x2, y2 = row["bbox"]
                        px, py = (x1 + x2) * width / 2000, (y1 + y2) * height / 2000
                    local_box = crop_box(px, py, width, height, CROP_FRACTIONS["local"])
                    box = crop_box(px, py, width, height, CROP_FRACTIONS[crop_profile])
                    if min(local_box[2] - local_box[0], local_box[3] - local_box[1]) < 8:
                        skipped["small_crop"] += 1
                        continue
                    state = STATE[row["annotation"]["state_before_action"]]
                    desired = [int(row[key].startswith("turn on "))
                               for key in ("posInstruction", "negInstruction")]
                    if desired != [1 - state, state]:
                        raise ValueError(f"Unexpected instruction pair: {name}")
                    crop = source.crop(box).resize(SIZE, Image.Resampling.BILINEAR)
                    samples[split].append((np.asarray(crop), {
                        "image": name, "rgb_sha256": digest, "box": box, "local_box": local_box,
                        "state": state,
                        "target": desired, "feature": row["annotation"]["feature"],
                        "instructions": [row["posInstruction"], row["negInstruction"]],
                    }))
            if used_images == limit:
                break
    if used_images != limit:
        raise ValueError(f"Need {limit} images, got {used_images}")

    held_out = {m["rgb_sha256"] for _, m in samples["test"]}
    skipped["test_image_hash"] = sum(m["rgb_sha256"] in held_out for _, m in samples["train"])
    samples["train"] = [(x, m) for x, m in samples["train"] if m["rgb_sha256"] not in held_out]
    packed = {}
    manifest = {"revision": REV, "archive_prefix_images": limit,
                "crop_profile": crop_profile, "skipped": dict(skipped)}
    for split, rows in samples.items():
        # A screenshot can annotate more than one target. Keep each distinct region once.
        unique = {(m["rgb_sha256"], tuple(m["local_box"])): (x, m) for x, m in rows}
        pixels = np.stack([x for x, _ in unique.values()])
        metadata = [m for _, m in unique.values()]
        packed[f"{split}_x"] = pixels
        packed[f"{split}_s"] = np.array([m["state"] for m in metadata], np.int64)
        manifest[split] = metadata
        print(split, "regions", len(metadata), "states", Counter(packed[f"{split}_s"]),
              "sources", Counter(m["image"].split("_")[0] for m in metadata), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "benchmark.npz", **packed)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print("skipped", dict(skipped))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=6000)
    parser.add_argument("--crop-profile", choices=CROP_FRACTIONS, default="local")
    args = parser.parse_args()
    prepare(args.raw, args.out, args.limit, args.crop_profile)
