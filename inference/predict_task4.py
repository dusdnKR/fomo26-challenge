#!/usr/bin/env python3
"""FOMO26 Task 4 — trigeminal neuralgia. 0=background, 1=nerve, 2=vessel."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fomo_infer as fi

APP = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = fi.load_manifest(APP)
    paths = fi.pick_paths(args, "task4", manifest)
    mask = fi.predict_mask(APP, "task4", paths, paths[0], fi.device_of_choice())
    fi.save_mask(mask, paths[0], args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
