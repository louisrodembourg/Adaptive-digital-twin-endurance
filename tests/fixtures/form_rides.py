"""Sorties synthetiques a la forme connue. Jamais dans `src/` : rien ici n'est mesure."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_rides(n: int = 300, drift: float = 0.0, noise: float = 6.0, seed: int = 0,
               step: tuple[int, float] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """(sorties, niveau vrai). `drift` : ecart-type par jour. `step` : (sortie, saut en %)."""
    rng = np.random.default_rng(seed)
    day = np.cumsum(rng.integers(1, 4, n))
    level = 530 + np.cumsum(rng.normal(0, drift * np.sqrt(np.diff(day, prepend=day[0]))))
    if step:
        level[step[0]:] += step[1]
    hr, seconds = rng.normal(140, 8, n), rng.uniform(2400, 9000, n)
    y = level + 9 * (hr - 140) / 10 - 4 * np.log(seconds / 3600) + rng.normal(0, noise, n)
    return pd.DataFrame({"time": pd.Timestamp("2020-01-01") + pd.to_timedelta(day, unit="D"),
                         "hr": hr, "seconds": seconds, "np_w": np.exp(y / 100)}), level
