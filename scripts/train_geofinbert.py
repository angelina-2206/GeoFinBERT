"""CLI Unified GeoFinBERT Training Entrypoint (Stage 1 DAPT + Stage 2 Fine-Tuning)."""

import argparse
from scripts.train_dapt import main as dapt_main
from scripts.train_classifier import main as clf_main


def main():
    parser = argparse.ArgumentParser(description="Train GeoFinBERT DAPT and/or Supervised Classifier")
    parser.add_argument("--stage", choices=["dapt", "classifier", "both"], default="both")
    args, unknown = parser.parse_known_args()
    import sys
    sys.argv = [sys.argv[0]] + unknown
    if args.stage in ("dapt", "both"):
        dapt_main()
    if args.stage in ("classifier", "both"):
        clf_main()


if __name__ == "__main__":
    main()
