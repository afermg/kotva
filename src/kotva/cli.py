"""Command-line interface for local Parquet profiles and reference bundles."""

import argparse
import json
from pathlib import Path

import polars as pl

from .pipeline import map_profiles


def main():
    parser = argparse.ArgumentParser(
        description="Experimental shared-compound JUMP calibration"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--drop-zero-mad",
        action="store_true",
        help="Drop up to 5%% zero-MAD features from both domains",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    result = map_profiles(
        pl.read_parquet(args.input), args.bundle, drop_zero_mad=args.drop_zero_mad
    )
    with args.output.open("xb") as stream:
        result.profiles.write_parquet(stream)
    print(json.dumps(result.diagnostics, indent=2))
