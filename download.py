"""Download the revision of the authors' benchmark used in the report."""
import argparse
from pathlib import Path
import subprocess

from prepare import REV

BASE = f"https://huggingface.co/datasets/ZrW00/StaR_state_control_benchmark/resolve/{REV}"
FILES = {
    "train.json": "data/state/state_control_benchmark_train.json",
    "test.json": "data/state/state_control_benchmark_test.json",
    "LICENSE": "LICENSE",
    "images.tar.gz": "GUIData/stateControlBenchmark.tar.gz",
}


def download(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = out / name
        if target.exists():
            continue
        part = target.with_suffix(target.suffix + ".part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--output", str(part), f"{BASE}/{url}"], check=True)
        part.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("raw"))
    download(parser.parse_args().out)
