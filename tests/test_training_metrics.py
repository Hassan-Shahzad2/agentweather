import numpy as np

from src.training import metrics as M


def test_regression_scores():
    s = M.regression([1, 2, 3, 4], [1, 2, 3, 5])
    assert s["n"] == 4 and s["mae"] == 0.25 and np.isclose(s["rmse"], 0.5)
    assert np.isclose(s["r2"], 1 - 1 / 5)
    assert M.regression([1, np.nan], [2, 3])["n"] == 1


def test_probability_rmse_is_sqrt_brier():
    s = M.probability([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert np.isclose(s["rmse"], np.sqrt(s["brier"])) and s["pr_auc"] == 1.0


def test_direction_wraps_around_north():
    assert M.angle_error([350], [10])[0] == 20
    r = np.radians([350.0, 90.0])
    p = np.radians([10.0, 100.0])
    s = M.direction(np.sin(r), np.cos(r), np.sin(p), np.cos(p), speed_true=[2.0, 0.5])
    assert s["n"] == 1 and np.isclose(s["circular_mae_deg"], 20)
