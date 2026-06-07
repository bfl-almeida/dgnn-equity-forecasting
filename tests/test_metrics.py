import numpy as np

from evaluation.metrics import (
    ic_information_ratio,
    information_coefficient,
    sharpe_ratio_from_signals,
)


def test_ic_perfect_ranking():
    target = np.array([[1.0, 2.0, 3.0, 4.0]])
    pred = np.array([[0.1, 0.2, 0.3, 0.4]])
    assert abs(information_coefficient(pred, target) - 1.0) < 1e-9


def test_ic_inverse_ranking():
    target = np.array([[1.0, 2.0, 3.0, 4.0]])
    pred = np.array([[0.4, 0.3, 0.2, 0.1]])
    assert abs(information_coefficient(pred, target) + 1.0) < 1e-9


def test_icir_nan_when_constant():
    # All-zero predictions across time → IC is undefined per row → ICIR is NaN
    target = np.random.RandomState(0).randn(20, 10)
    pred = np.zeros_like(target)
    assert np.isnan(ic_information_ratio(pred, target))


def test_sharpe_positive_for_high_snr_signal():
    rng = np.random.default_rng(0)
    target = rng.standard_normal((200, 20))
    pred = target + 0.1 * rng.standard_normal((200, 20))
    s = sharpe_ratio_from_signals(pred, target)
    assert s > 5.0


def test_sharpe_near_zero_for_random_pred():
    rng = np.random.default_rng(0)
    target = rng.standard_normal((200, 20))
    pred = rng.standard_normal((200, 20))
    s = sharpe_ratio_from_signals(pred, target)
    assert abs(s) < 3.0  # noise band, no structural edge
