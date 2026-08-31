#!/usr/bin/env python3
"""FOMO26 Task 5 — polymicrogyria classification. One probability to a .txt."""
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
    paths = fi.pick_paths(args, "task5", manifest)
    p = fi.predict_scalar(APP, "task5", paths, fi.device_of_choice())
    fi.save_scalar(min(max(p, 0.0), 1.0), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
