#!/usr/bin/env python3
"""FOMO26 Task 1 — infarct classification. Writes one probability to a .txt."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fomo_infer as fi

APP = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flair")
    ap.add_argument("--dwi")
    ap.add_argument("--adc")
    ap.add_argument("--t2s")
    ap.add_argument("--swi")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = fi.load_manifest(APP)
    paths = fi.pick_paths(args, "task1", manifest)
    p = fi.predict_scalar(APP, "task1", paths, fi.device_of_choice())
    fi.save_scalar(min(max(p, 0.0), 1.0), args.output)   # the queue requires [0,1]
    return 0


if __name__ == "__main__":
    sys.exit(main())
