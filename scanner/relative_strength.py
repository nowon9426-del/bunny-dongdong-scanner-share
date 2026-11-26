"""Price momentum percentile, ranked within each country's analyzed universe."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


_LOOKBACK_WEIGHTS = ((63, 0.4), (126, 0.2), (189, 0.2), (252, 0.2))


def rs_raw_series(close: pd.Series) -> pd.Series:
    valid_close = close.where(close.gt(0))
    result = sum(
        weight * valid_close.pct_change(window, fill_method=None)
        for window, weight in _LOOKBACK_WEIGHTS
    )
    return result.where(np.isfinite(result)).rename("rs_raw")


def latest_rs_raw(close: pd.Series) -> float | None:
    if len(close) <= _LOOKBACK_WEIGHTS[-1][0]:
        return None
    values = close.to_numpy(dtype=float, na_value=np.nan)
    latest = values[-1]
    records = [(values[-1 - window], weight) for window, weight in _LOOKBACK_WEIGHTS]
    if not np.isfinite(latest) or latest <= 0 or any(not np.isfinite(level) or level <= 0 for level, _ in records):
        return None
    result = sum(weight * (latest / level - 1) for level, weight in records)
    return float(result) if np.isfinite(result) else None


def percentile_rank(raw_scores: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Percentile rank with average ranks for ties and missing scores excluded."""
    scores = raw_scores.where(np.isfinite(raw_scores))
    axis = 1 if scores.ndim == 2 else 0
    return scores.rank(axis=axis, method="average", pct=True) * 100.0


def rank_relative_strength(frames: Mapping[str, pd.DataFrame]) -> pd.Series:
    scores = {key: latest_rs_raw(bars["close"]) for key, bars in frames.items()}
    return percentile_rank(pd.Series(scores, dtype=float)).rename("rs_percentile")
