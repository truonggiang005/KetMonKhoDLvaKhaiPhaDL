"""Build local artifacts from the verified OpenAQ archive."""
import argparse
import json
from pathlib import Path

from .services import retrain_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    report = retrain_pipeline(args.raw, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
