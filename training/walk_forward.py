"""Walk-forward validation splits.

K-fold is invalid for time series. We use an expanding-window walk-forward
scheme. For each fold:

    train: [0, train_end)
    val:   [train_end, val_end)
    test:  [val_end, test_end)

After scoring, the window slides forward by `step_days` and the next fold is
emitted. The train end keeps expanding (or shifts forward by step) depending on
the `expanding` flag.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WalkForwardFold:
    fold: int
    train_start: int
    train_end: int      # exclusive
    val_start: int
    val_end: int        # exclusive
    test_start: int
    test_end: int       # exclusive

    def train_indices(self) -> range:
        return range(self.train_start, self.train_end)

    def val_indices(self) -> range:
        return range(self.val_start, self.val_end)

    def test_indices(self) -> range:
        return range(self.test_start, self.test_end)


def walk_forward_splits(
    total_length: int,
    train_window: int,
    val_window: int,
    test_window: int,
    step: int,
    expanding: bool = True,
) -> list[WalkForwardFold]:
    """Generate walk-forward folds.

    Parameters
    ----------
    total_length : int
        Total number of timesteps available.
    train_window : int
        Initial size of the training window.
    val_window, test_window : int
        Sizes of the validation and test windows (rolled with the walk).
    step : int
        Step (in days) between successive folds.
    expanding : bool
        If True, each fold's training set grows from `train_start = 0` up to a
        moving `train_end`. If False, the training window has fixed length and
        slides forward.
    """
    folds: list[WalkForwardFold] = []
    fold = 0
    train_start = 0
    train_end = train_window
    while train_end + val_window + test_window <= total_length:
        val_start = train_end
        val_end = val_start + val_window
        test_start = val_end
        test_end = test_start + test_window

        folds.append(
            WalkForwardFold(
                fold=fold,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )

        fold += 1
        train_end += step
        if not expanding:
            train_start += step

    return folds
