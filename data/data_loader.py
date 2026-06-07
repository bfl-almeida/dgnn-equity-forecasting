"""OHLCV data loading from yfinance.

Downloads daily OHLCV for a list of tickers and aligns them onto a common trading
calendar. Missing values are forward-filled, then back-filled, with rows where any
ticker is still missing dropped. The returned object has shape

    (T, N, F)

where T is the number of trading days, N the number of tickers, and F the number
of OHLCV fields. The ticker order matches `tickers`.
"""
from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


OHLCV_FIELDS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")


def _try_import_yfinance():
    try:
        import yfinance as yf
        return yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "yfinance is required for data loading. Install with `pip install yfinance`."
        ) from exc


def load_ohlcv(
    tickers: Iterable[str],
    start_date: str,
    end_date: str,
    interval: str = "1d",
) -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Download and align OHLCV data for a list of tickers.

    Parameters
    ----------
    tickers : iterable of str
        Tickers to download.
    start_date, end_date : str
        ISO date strings (YYYY-MM-DD).
    interval : str
        yfinance interval (default daily).

    Returns
    -------
    ohlcv : np.ndarray, shape (T, N, 5)
        Array of OHLCV values. NaNs filled then dropped.
    dates : pd.DatetimeIndex, length T
    tickers : list[str], length N
    """
    yf = _try_import_yfinance()
    tickers = list(tickers)

    logger.info("Downloading OHLCV for %d tickers from %s to %s", len(tickers), start_date, end_date)
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval=interval,
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    # yfinance returns a multi-index column frame: (ticker, field).
    # Normalise into a 3-D ndarray.
    panels = []
    valid_tickers: list[str] = []
    for tkr in tickers:
        try:
            sub = raw[tkr][list(OHLCV_FIELDS)]
        except KeyError:
            logger.warning("Ticker %s missing in download; skipping.", tkr)
            continue
        sub = sub.ffill().bfill()
        panels.append(sub)
        valid_tickers.append(tkr)

    if not panels:
        raise RuntimeError("No tickers successfully downloaded.")

    # Align on common index
    aligned = pd.concat(panels, axis=1, keys=valid_tickers).dropna()
    dates = aligned.index

    # Reshape (T, N*5) -> (T, N, 5)
    arr = aligned.values.reshape(len(dates), len(valid_tickers), len(OHLCV_FIELDS))
    logger.info("Loaded %s array (T=%d, N=%d).", arr.shape, arr.shape[0], arr.shape[1])
    return arr, dates, valid_tickers
