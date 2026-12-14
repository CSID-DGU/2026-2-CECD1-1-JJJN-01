"""Statistics: bootstrap 95% CI of a mean, paired Wilcoxon signed-rank, Holm correction."""
import numpy as np
from scipy.stats import wilcoxon

RNG = np.random.default_rng(0)


def mean_ci(x, n_boot=2000, alpha=0.05):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(x) == 1 or np.all(x == x[0]):
        return float(x.mean()), float(x.mean()), float(x.mean()), len(x)
    idx = RNG.integers(0, len(x), (n_boot, len(x)))
    bm = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(bm, alpha / 2)), float(np.quantile(bm, 1 - alpha / 2)), len(x)


def paired_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) == 0:
        return np.nan
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(a[ok], b[ok], zero_method="zsplit").pvalue)


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.flatnonzero(~np.isnan(ps))
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out
