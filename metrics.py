"""Metric functions for Project 2 (Group 2, Trustworthy AI seminar).

We all import from here so every number in the project is computed the same way:
    from metrics import accuracy, nll, nll_from_logits, brier, ece, reliability_bins, softmax

Conventions (also stated in the README):
  - p: probabilities, shape (N, 10), class order 0-9. z: logits, shape (N, 10). y: labels, shape (N,).
  - NLL: natural log, averaged over examples. From probabilities we clip at FLOOR = 1e-12;
    for the MLP we compute it from logits instead (no floor needed), per the guideline.
  - Brier: sum over the 10 classes of (p - one_hot)^2, then averaged over examples (range 0 to 2).
  - ECE: top-label, 15 equal-width bins on [0, 1]; bin k holds confidences in [k/15, (k+1)/15),
    the last bin also holds 1.0. Each bin is weighted by its share of examples.

`python metrics.py` runs a small example we worked out by hand.
"""
import numpy as np

N_BINS = 15
FLOOR = 1e-12


# --- logits to probabilities ---

def log_softmax(z, T=1.0):
    """Log-probabilities from logits, with temperature T."""
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)          # same result, but exp() can't overflow
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z, T=1.0):
    """Probabilities from logits, with temperature T."""
    return np.exp(log_softmax(z, T))


# --- metrics ---

def accuracy(p, y):
    """Fraction of examples where the top class is the true class."""
    return float((np.argmax(p, axis=1) == y).mean())


def nll(p, y, floor=FLOOR):
    """Negative log-likelihood from probabilities: mean of -ln(p of the true class)."""
    p_true = np.asarray(p, dtype=np.float64)[np.arange(len(y)), y]
    return float(-np.log(np.clip(p_true, floor, None)).mean())


def nll_from_logits(z, y, T=1.0):
    """Negative log-likelihood from logits. We use this for the MLP (optionally with T)."""
    return float(-log_softmax(z, T)[np.arange(len(y)), y].mean())


def brier(p, y):
    """Multiclass Brier score: sum over classes of (p - one_hot)^2, mean over examples."""
    p = np.asarray(p, dtype=np.float64)
    one_hot = np.eye(p.shape[1])[y]
    return float(((p - one_hot) ** 2).sum(axis=1).mean())


def reliability_bins(p, y, n_bins=N_BINS):
    """Count, accuracy and mean confidence for each bin (top label, equal-width bins)."""
    conf = np.asarray(p).max(axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(b, minlength=n_bins)
    safe = np.maximum(counts, 1)                   # empty bins would divide by zero
    acc = np.bincount(b, weights=correct, minlength=n_bins) / safe
    mean_conf = np.bincount(b, weights=conf, minlength=n_bins) / safe
    return {"counts": counts, "acc": acc, "conf": mean_conf,
            "edges": np.linspace(0, 1, n_bins + 1)}


def ece(p, y, n_bins=N_BINS):
    """Expected calibration error: |accuracy - confidence| per bin, weighted by the bin's share of examples."""
    r = reliability_bins(p, y, n_bins)
    return float((r["counts"] / len(y) * np.abs(r["acc"] - r["conf"])).sum())


# --- bootstrap ---

def bootstrap_indices(n, n_boot=1000, seed=0):
    """Resample indices. Draw these once and reuse them for every method (guideline)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(metric, a, y, idx, level=0.95):
    """metric(a, y) on the full test set plus a bootstrap interval."""
    vals = np.array([metric(a[i], y[i]) for i in idx])
    lo, hi = np.quantile(vals, [(1 - level) / 2, (1 + level) / 2])
    return {"value": metric(a, y), "low": float(lo), "high": float(hi)}


def bootstrap_diff(metric, a, b, y, idx, level=0.95, metric_b=None):
    """metric(a) - metric(b) with a bootstrap interval. Both sides use the same resamples.

    Pass metric_b if b needs a different function, e.g. MLP NLL from logits
    vs. ensemble NLL from probabilities.
    """
    metric_b = metric_b or metric
    diffs = np.array([metric(a[i], y[i]) - metric_b(b[i], y[i]) for i in idx])
    lo, hi = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return {"diff": metric(a, y) - metric_b(b, y), "low": float(lo), "high": float(hi)}


# --- sanity check ---

def self_test():
    """Two images, two classes; expected values computed by hand."""
    p = np.array([[0.9, 0.1],     # true class 0, predicted 0 (right), confidence 0.9
                  [0.6, 0.4]])    # true class 1, predicted 0 (wrong), confidence 0.6
    y = np.array([0, 1])
    assert np.isclose(accuracy(p, y), 0.5)                                    # 1 of 2 right
    assert np.isclose(nll(p, y), -(np.log(0.9) + np.log(0.4)) / 2)            # 0.5108
    assert np.isclose(brier(p, y), ((0.1**2 + 0.1**2) + (0.6**2 + 0.6**2)) / 2)  # 0.37
    assert np.isclose(ece(p, y, n_bins=2), 0.25)   # one bin [0.5, 1]: conf 0.75, acc 0.5
    z = np.array([[2.0, 0.5, -1.0], [0.0, 3.0, 1.0]])
    assert np.isclose(nll_from_logits(z, np.array([0, 2])), nll(softmax(z), np.array([0, 2])))  # both NLLs agree
    assert np.allclose(softmax(z, T=1e6), 1 / 3, atol=1e-5)                   # huge T -> uniform
    assert (softmax(z, T=2).argmax(1) == softmax(z).argmax(1)).all()          # T doesn't change the top class
    print("metrics.py: all checks passed")
    print(f"  accuracy {accuracy(p, y):.3f} | NLL {nll(p, y):.3f} | Brier {brier(p, y):.3f} | ECE (2 bins) {ece(p, y, 2):.3f}")


if __name__ == "__main__":
    self_test()