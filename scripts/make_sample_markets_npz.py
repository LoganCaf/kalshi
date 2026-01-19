from __future__ import annotations

from pathlib import Path

import numpy as np


def main() -> None:
    """
    Create a small synthetic markets dataset compatible with Game().

    The environment expects:
    - multiple arrays stored in an .npz file
    - each array shaped [T, F]
    - the "yes price" columns used by Game() are at indices: 1 + 5*i for i in [0..5]
    """
    out_path = Path("markets_by_event.npz")
    rng = np.random.default_rng(5716)

    num_markets = 3
    T = 400  # must be > logSize
    F = 1 + 5 * 6  # matches Game's fixed 6 positions

    arrays = {}
    for m in range(num_markets):
        x = rng.normal(0, 1, size=(T, F)).astype(np.float32)

        # Fill the "price-like" columns with values in [0.05, 0.95]
        for i in range(6):
            price_col = 1 + 5 * i
            x[:, price_col] = rng.uniform(0.05, 0.95, size=T).astype(np.float32)

        arrays[f"market_{m}"] = x

    np.savez(out_path, **arrays)
    print(f"Wrote {out_path} with {num_markets} markets, shape=({T},{F}).")


if __name__ == "__main__":
    main()

