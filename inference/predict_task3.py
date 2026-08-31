#!/usr/bin/env python3
"""FOMO26 Task 3 — brain age. Writes the predicted age in years to a .txt."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fomo_infer as fi

APP = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = fi.load_manifest(APP)
    paths = fi.pick_paths(args, "task3", manifest)
    # No value_range on this queue -- age is reported as-is, only kept finite.
    fi.save_scalar(round(fi.predict_scalar(APP, "task3", paths,
                                           fi.device_of_choice()), 4), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
