"""Unit tests for src/calibrate.py (synthetic data — no model or dataset needed)."""
import numpy as np

from src import calibrate as cal


def _inflated_scores(n=20000, seed=0):
    """True risk ~9%, but scores pushed upward the way class weighting does."""
    rng = np.random.default_rng(seed)
    true_p = rng.beta(1.2, 12, size=n)
    y = rng.binomial(1, true_p)
    raw = true_p ** 0.4            # monotone distortion: same ranking, wrong scale
    return y, raw


def test_isotonic_fixes_the_scale_but_keeps_the_ranking():
    y, raw = _inflated_scores()
    p = np.clip(cal.fit_isotonic(raw, y).predict(raw), 0, 1)
    assert raw.mean() - y.mean() > 0.2                 # raw scores are badly inflated
    assert abs(p.mean() - y.mean()) < 0.005            # calibrated mean matches reality
    assert cal.expected_calibration_error(y, p) < cal.expected_calibration_error(y, raw)


def test_cost_threshold_formula():
    costs = {"readmission_cost": 10000.0, "intervention_cost": 1000.0, "effectiveness": 0.5}
    assert cal.cost_threshold(costs) == 0.2


def test_net_savings_arithmetic():
    costs = {"readmission_cost": 1000.0, "intervention_cost": 100.0, "effectiveness": 0.5}
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.1])
    r = cal.net_savings(y, p, 0.5, costs)
    # flagged: one true positive (saves 0.5*1000) and one false positive; 2 interventions cost 200
    assert (r["flagged"], r["true_positives"], r["net_saving"]) == (2, 1, 300.0)


def test_flag_nobody_saves_nothing():
    y, raw = _inflated_scores(n=1000)
    assert cal.net_savings(y, raw, 1.01)["net_saving"] == 0.0
