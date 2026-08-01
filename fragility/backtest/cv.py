"""Walk-forward and purged k-fold cross-validation with embargo.

Standard k-fold is invalid on this problem for two compounding reasons. Labels
are forward-looking -- "did a drawdown begin within the next 90 days" -- so a
label in the training set overlaps in time with features in the test set. And
features are persistent, so adjacent observations are nearly duplicates. The
combination lets a model memorise an episode and score well on a "held-out" fold
drawn from the same episode.

Purging removes training observations whose label window overlaps the test fold.
Embargo additionally drops training observations immediately *after* the test
fold, because serial correlation in the features leaks information backwards
across the boundary.

The embargo is sized to the model's longest claimed signal lead time
(:meth:`Registry.max_lead_time`), not to a convenient constant. A signal claiming
a 270-day lead must be tested with a 270-day embargo, which is expensive in
usable sample -- and that expense is the honest price of the claim.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

__all__ = ["PurgedKFold", "walk_forward_splits", "Split"]


@dataclass(frozen=True, slots=True)
class Split:
    train_idx: tuple[int, ...]
    test_idx: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.test_idx)


@dataclass
class PurgedKFold:
    """K-fold over time-ordered observations with purging and embargo.

    ``label_horizon_days`` is how far forward each observation's label looks;
    ``embargo_days`` is the additional buffer after each test fold.
    """

    n_splits: int = 5
    label_horizon_days: int = 90
    embargo_days: int = 0

    def split(self, dates: Sequence[_dt.date]) -> Iterator[Split]:
        n = len(dates)
        if n < self.n_splits * 2:
            raise ValueError(
                f"{n} observations cannot support {self.n_splits} folds with purging; "
                f"either lengthen the sample or reduce n_splits"
            )
        if any(dates[i] > dates[i + 1] for i in range(n - 1)):
            raise ValueError("dates must be sorted ascending")

        fold_size = n // self.n_splits
        for k in range(self.n_splits):
            lo = k * fold_size
            hi = n if k == self.n_splits - 1 else (k + 1) * fold_size
            test_idx = tuple(range(lo, hi))
            test_start, test_end = dates[lo], dates[hi - 1]

            purge_from = test_start - _dt.timedelta(days=self.label_horizon_days)
            embargo_to = test_end + _dt.timedelta(days=self.embargo_days)

            train_idx = tuple(
                i for i in range(n)
                if not (lo <= i < hi)
                # purge: training label window would overlap the test fold
                and not (purge_from <= dates[i] <= test_end)
                # embargo: immediately after the test fold
                and not (test_end < dates[i] <= embargo_to)
            )
            if not train_idx:
                raise ValueError(
                    f"fold {k}: purge+embargo removed the entire training set. The "
                    f"claimed lead time ({self.label_horizon_days}d) is too long "
                    f"relative to the sample."
                )
            yield Split(train_idx, test_idx)


def walk_forward_splits(
    dates: Sequence[_dt.date],
    min_train_days: int = 365 * 5,
    test_days: int = 365,
    embargo_days: int = 0,
    step_days: Optional[int] = None,
) -> list[Split]:
    """Expanding-window walk-forward. The only structure that mirrors live use.

    Training always precedes testing in time, the training window expands, and an
    embargo separates the two. No fold ever sees the future, which is the entire
    point: any performance number not produced this way is a curve fit.
    """
    n = len(dates)
    if n == 0:
        return []
    step = step_days if step_days is not None else test_days
    splits: list[Split] = []
    start = dates[0]

    cursor = start + _dt.timedelta(days=min_train_days)
    while True:
        train_end = cursor
        test_start = train_end + _dt.timedelta(days=embargo_days)
        test_end = test_start + _dt.timedelta(days=test_days)
        if test_start > dates[-1]:
            break
        train_idx = tuple(i for i in range(n) if dates[i] <= train_end)
        test_idx = tuple(i for i in range(n) if test_start < dates[i] <= test_end)
        if train_idx and test_idx:
            splits.append(Split(train_idx, test_idx))
        cursor = cursor + _dt.timedelta(days=step)
        if cursor > dates[-1]:
            break
    return splits
