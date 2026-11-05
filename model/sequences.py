"""Fixed-length feature windows, time-ordered splits and feature scaling."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

BAR = pd.Timedelta(hours=1)
# Default gap between splits: the label horizon (6 hours).
DEFAULT_EMBARGO = pd.Timedelta(hours=6)


def make_windows(
    features: pd.DataFrame, labels: pd.Series, seq_len: int
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build one window per labeled bar: the ``seq_len`` hourly feature rows ending at it.

    Returns X with shape (n, seq_len, n_features), y with shape (n,), and the
    bar time each window ends at. Windows that would span missing hours are
    skipped, so every window is ``seq_len`` consecutive hours.
    """
    values = features.to_numpy(dtype=np.float32)
    index = features.index
    xs, ys, ends = [], [], []
    for end in range(seq_len - 1, len(index)):
        start = end - seq_len + 1
        if index[end] - index[start] != (seq_len - 1) * BAR:
            continue
        if index[end] not in labels.index:
            continue
        xs.append(values[start : end + 1])
        ys.append(labels.loc[index[end]])
        ends.append(index[end])

    n_features = values.shape[1]
    x = np.stack(xs) if xs else np.empty((0, seq_len, n_features), dtype=np.float32)
    return x, np.asarray(ys, dtype=np.int64), pd.DatetimeIndex(ends)


def time_split(
    times: pd.DatetimeIndex,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    embargo: pd.Timedelta = DEFAULT_EMBARGO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sample positions into train, validation and test, in time order.

    A label at t depends on prices up to t + horizon, so samples within
    ``embargo`` (the label horizon) of the next split are dropped. Otherwise
    the last training labels would be computed from prices in the validation
    period.
    """
    n = len(times)
    # round, not int, so floating-point error in the fractions can't move a
    # boundary down by one sample.
    train_end = round(n * train_frac)
    val_end = round(n * (train_frac + val_frac))
    train = np.arange(0, train_end)
    val = np.arange(train_end, val_end)
    test = np.arange(val_end, n)

    if len(val):
        train = train[times[train] + embargo < times[val[0]]]
    if len(test):
        val = val[times[val] + embargo < times[test[0]]]
    return train, val, test


@dataclass(frozen=True)
class Standardizer:
    """Per-feature scaling fit on training data and reused unchanged at serving time."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        rows = x.reshape(-1, x.shape[-1]).astype(np.float64)
        std = rows.std(axis=0)
        std[std == 0] = 1.0  # constant feature: leave it centered, don't divide by 0
        return cls(tuple(rows.mean(axis=0).tolist()), tuple(std.tolist()))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - np.asarray(self.mean)) / np.asarray(self.std)).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "Standardizer":
        return cls(tuple(data["mean"]), tuple(data["std"]))
