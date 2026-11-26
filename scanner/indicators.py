"""Indicators calculated on closed, split-consistent daily bars."""

import numpy as np
import pandas as pd


def true_range(bars: pd.DataFrame) -> pd.Series:
    previous_close = bars["close"].shift()
    return pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - previous_close).abs(),
            (bars["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1).where(bars[["high", "low", "close"]].notna().all(axis=1))


def wilder_atr(bars: pd.DataFrame, period: int = 20) -> pd.Series:
    if period < 1:
        raise ValueError("ATR period must be positive.")
    ranges = true_range(bars)
    values = ranges.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    consecutive = 0
    running_sum = 0.0
    average = np.nan
    for index, value in enumerate(values):
        if not np.isfinite(value):
            consecutive = 0
            running_sum = 0.0
            continue
        consecutive += 1
        if consecutive < period:
            running_sum += value
            continue
        if consecutive == period:
            average = (running_sum + value) / period
        else:
            average += (value - average) / period
        result[index] = average
    return pd.Series(result, index=bars.index, name=f"atr{period}")
