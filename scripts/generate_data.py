#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from robdesign.data import build_xfoil_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and cache XFoil Cp dataset.")
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--cal", type=int, default=100)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=Path("data/xfoil_cache.npz"))
    args = parser.parse_args()

    build_xfoil_datasets(
        n_train=args.train,
        n_cal=args.cal,
        n_test=args.test,
        grid_size=args.grid,
        seed=args.seed,
        cache_path=args.cache,
    )
    print(f"Cached dataset at {args.cache}")


if __name__ == "__main__":
    main()
