"""Event study around large flow days with a rolling mean return model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]


def select_event_days(flow: FloatArray, quantile: float = 0.95, min_gap: int = 5, absolute: bool = True) -> list[int]:
    """Indices of large flow days, thinned so events are at least min_gap apart.

    Larger flows are kept first when two events are too close.
    """
    f = np.abs(flow) if absolute else np.asarray(flow, dtype=np.float64)
    thr = np.nanquantile(f, quantile)
    cand = [int(i) for i in np.flatnonzero(f >= thr)]
    cand.sort(key=lambda i: -f[i])
    chosen: list[int] = []
    for i in cand:
        if all(abs(i - j) >= min_gap for j in chosen):
            chosen.append(i)
    return sorted(chosen)


@dataclass(frozen=True)
class EventStudy:
    """Abnormal returns by event and relative day, with cross-event statistics."""

    rel_days: NDArray[np.int64]
    abnormal: FloatArray  # events x relative days
    event_index: list[int]
    mean_ar: FloatArray
    mean_car: FloatArray
    car_t: FloatArray  # cross-sectional t-statistic of the CAR at each relative day
    car_p: FloatArray

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "rel_day": self.rel_days,
                "mean_ar": self.mean_ar,
                "mean_car": self.mean_car,
                "t": self.car_t,
                "p": self.car_p,
            }
        )


def event_study(
    returns: FloatArray,
    events: list[int],
    pre: int = 5,
    post: int = 10,
    estimation: int = 60,
    gap: int = 1,
) -> EventStudy:
    """Abnormal returns versus a mean return estimated before the event window.

    The expected return is the mean over the estimation days that end gap days
    before the window starts. The CAR accumulates from day -pre. The t-statistic
    at each relative day tests mean CAR equal to zero across events. Events
    without a full estimation and event window are dropped.
    """
    r = np.asarray(returns, dtype=np.float64)
    rel = np.arange(-pre, post + 1)
    rows: list[FloatArray] = []
    kept: list[int] = []
    for e in events:
        start = e - pre
        est_end = start - gap
        est_start = est_end - estimation
        if est_start < 0 or e + post >= r.size:
            continue
        mu = r[est_start:est_end].mean()
        rows.append(r[start : e + post + 1] - mu)
        kept.append(e)
    if len(rows) < 2:
        raise ValueError("need at least two usable events")
    ar = np.vstack(rows)
    car = np.cumsum(ar, axis=1)
    res = stats.ttest_1samp(car, 0.0, axis=0)
    return EventStudy(
        rel_days=rel.astype(np.int64),
        abnormal=ar,
        event_index=kept,
        mean_ar=ar.mean(axis=0),
        mean_car=car.mean(axis=0),
        car_t=np.asarray(res.statistic, dtype=np.float64),
        car_p=np.asarray(res.pvalue, dtype=np.float64),
    )


def reversal_test(study: EventStudy, peak_day: int, end_day: int) -> tuple[float, float]:
    """Does the CAR fall back after the peak day. Returns the mean change and p-value.

    The change in CAR between peak_day and end_day is tested across events with a
    one sample t-test.
    """
    car = np.cumsum(study.abnormal, axis=1)
    i = int(np.flatnonzero(study.rel_days == peak_day)[0])
    j = int(np.flatnonzero(study.rel_days == end_day)[0])
    d = car[:, j] - car[:, i]
    res = stats.ttest_1samp(d, 0.0)
    return float(d.mean()), float(res.pvalue)
