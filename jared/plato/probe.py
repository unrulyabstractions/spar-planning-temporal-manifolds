"""Ridge probe for log10 horizon, cross-validated with whole horizons held out (memory: probe CV leaks)."""

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

ALPHAS = np.logspace(-1, 5, 7)


def heldout_predictions(x, log_h, folds=5):
    """Out-of-fold predictions of log_h from x [n, d]; each fold holds out whole horizon values."""
    x = np.asarray(x, np.float64)
    groups = np.round(log_h, 6)
    pred = np.zeros(len(log_h))
    for train, test in GroupKFold(folds).split(x, log_h, groups):
        mean = x[train].mean(0)
        model = RidgeCV(alphas=ALPHAS).fit(x[train] - mean, log_h[train])
        pred[test] = model.predict(x[test] - mean)
    return pred


def heldout_r2(x, log_h):
    pred = heldout_predictions(x, log_h)
    return 1 - np.sum((pred - log_h) ** 2) / np.sum((log_h - log_h.mean()) ** 2)


def fit_probe(x, log_h):
    """(mean, ridge model) fit on all rows, for applying one model's probe elsewhere."""
    x = np.asarray(x, np.float64)
    mean = x.mean(0)
    return mean, RidgeCV(alphas=ALPHAS).fit(x - mean, log_h)
