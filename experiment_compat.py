"""Optional-dependency handling: scikit-learn and SciPy, with NumPy fallbacks.

If scikit-learn or SciPy is missing, the experiment uses the built-in NumPy versions
below (logistic regression with the same elastic-net objective, scalers, ranks, a
1-D minimiser). With scikit-learn installed and ``use_sklearn=True`` the baseline
matches the legacy script exactly.
"""

import re
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from scipy.stats import rankdata
    from scipy.optimize import minimize_scalar
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    HAVE_SKLEARN = True
    SKLEARN_VERSION = tuple(int(x) for x in re.findall(r"\d+", sklearn.__version__)[:2])
except ImportError:
    sklearn = None
    HAVE_SKLEARN = False
    SKLEARN_VERSION = (0, 0)


if not HAVE_SCIPY:
    def rankdata(a):
        """Ranks starting at 1; ties get their average rank (as scipy.stats.rankdata)."""
        a = np.asarray(a)
        order = np.argsort(a, kind="mergesort")
        _, inv, counts = np.unique(a[order], return_inverse=True, return_counts=True)
        avg = np.cumsum(counts) - (counts - 1) / 2.0
        ranks = np.empty(len(a))
        ranks[order] = avg[inv]
        return ranks

    class _MinResult:
        def __init__(self, x):
            self.x = x

    def minimize_scalar(f, bounds, method="bounded", tol=1e-7):
        """Golden-section search on ``bounds``; enough for the 1-D temperature fit."""
        a, b = bounds
        g = (np.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = f(c), f(d)
        for _ in range(300):
            if abs(b - a) < tol:
                break
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = f(d)
        return _MinResult((a + b) / 2)


class NumpyStandardScaler:
    """Standardisation with population spread, as sklearn.preprocessing.StandardScaler."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_


class NumpyMinMaxScaler:
    """Scaling to [0, 1] on the fitted rows, as sklearn.preprocessing.MinMaxScaler."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.min_ = X.min(axis=0)
        rng = X.max(axis=0) - self.min_
        self.range_ = np.where(rng > 0, rng, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.min_) / self.range_


class NumpyLogisticRegression:
    """Elastic-net logistic regression with scikit-learn's objective.

    Minimises ``C * sum(log loss) + (1 - l1_ratio) / 2 * ||w||^2 + l1_ratio * ||w||_1``
    (intercept not penalised) by accelerated proximal gradient (FISTA).
    """

    def __init__(self, C=1.0, l1_ratio=0.0, max_iter=3000, tol=1e-6):
        self.C, self.l1_ratio, self.max_iter, self.tol = C, l1_ratio, max_iter, tol

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, p = X.shape
        alpha = 1.0 / (self.C * n)                       # objective divided by C * n
        lam2, lam1 = alpha * (1 - self.l1_ratio), alpha * self.l1_ratio
        Xa = np.column_stack([X, np.ones(n)])
        L = 0.25 * np.linalg.eigvalsh(Xa.T @ Xa / n).max() + lam2
        step = 1.0 / L
        ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        w, b = np.zeros(p), np.log(ybar / (1 - ybar))
        wz, bz, t = w.copy(), b, 1.0
        for it in range(self.max_iter):
            g = self._sigmoid(X @ wz + bz) - y
            gw = X.T @ g / n + lam2 * wz
            u = wz - step * gw
            w_new = np.sign(u) * np.maximum(np.abs(u) - step * lam1, 0.0)
            b_new = bz - step * g.mean()
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            wz = w_new + ((t - 1) / t_new) * (w_new - w)
            bz = b_new + ((t - 1) / t_new) * (b_new - b)
            change = max(np.max(np.abs(w_new - w)) if p else 0.0, abs(b_new - b))
            w, b, t = w_new, b_new, t_new
            if change < self.tol:
                break
        self.coef_, self.intercept_, self.n_iter_ = w[None, :], np.array([b]), it + 1
        return self

    def predict_proba(self, X):
        p = self._sigmoid(np.asarray(X, float) @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1 - p, p])


def roc_curve(y, score):
    """False and true positive rates at every distinct threshold (as sklearn.metrics.roc_curve)."""
    y = np.asarray(y, float)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    distinct = np.r_[np.where(np.diff(score))[0], len(score) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    return fpr, tpr, np.r_[np.inf, score[distinct]]


def sklearn_in_use(use_sklearn: bool) -> bool:
    """True when scikit-learn is installed and the settings allow it."""
    return HAVE_SKLEARN and use_sklearn


def make_logreg(C: float, l1_ratio: float, *, use_sklearn: bool):
    """Returns an unfitted elastic-net logistic regression.

    Args:
        C: Inverse regularisation strength.
        l1_ratio: Share of the L1 penalty (0 = Ridge, 1 = Lasso).
        use_sklearn: Whether scikit-learn may be used when installed.
    """
    if not sklearn_in_use(use_sklearn):
        return NumpyLogisticRegression(C=C, l1_ratio=l1_ratio)
    kw = dict(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=2000, tol=1e-3)
    if SKLEARN_VERSION < (1, 8):
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def make_scaler(name: str, *, use_sklearn: bool):
    """Returns an unfitted standard ('standard') or min-max scaler."""
    if not sklearn_in_use(use_sklearn):
        return NumpyStandardScaler() if name == "standard" else NumpyMinMaxScaler()
    return StandardScaler() if name == "standard" else MinMaxScaler()
