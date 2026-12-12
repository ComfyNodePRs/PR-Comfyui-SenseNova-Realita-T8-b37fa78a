"""Run with ComfyUI's Python or a system Python; only the standard library is used."""
import argparse
from pathlib import Path
from realita_native.examples import IDS, example

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[2] / "input")
    args = parser.parse_args()
    for mode in IDS:
        print(mode, example(mode, args.input)["reference_image"][0])
