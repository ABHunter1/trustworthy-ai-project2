"""Metric functions for Project 2 (Group 2, Trustworthy AI seminar).

What this file is for
---------------------
This is our shared "ruler". Every number in the project (accuracy, NLL, Brier,
ECE, bootstrap intervals) comes from these functions, so all three of us
measure things the same way. Import it like this:

    from metrics import accuracy, nll, nll_from_logits, brier, ece, reliability_bins, softmax

The file has five blocks:
  1. Logits to probabilities (softmax, with a temperature T)
  2. The scores: accuracy, NLL, Brier
  3. Calibration: reliability bins and ECE
  4. Bootstrap: is a difference between two models real, or just luck?
  5. Self-test: a tiny example we checked by hand

Conventions (also stated in the README)
---------------------------------------
  - p: probabilities, shape (N, 10), class order 0-9.
    z: logits (raw model scores), shape (N, 10).
    y: true labels, shape (N,).
  - NLL: natural log, averaged over examples. From probabilities we clip at
    FLOOR = 1e-12 so log(0) can't happen. For the MLP we compute NLL straight
    from the logits instead, so no clipping is needed (guideline rule).
  - Brier: sum over the 10 classes of (p - one_hot)^2, then averaged over
    examples. Range 0 (perfect) to 2 (worst). Some libraries also divide by
    the number of classes; we don't.
  - ECE: top-label, 15 equal-width bins on [0, 1]. Bin k holds confidences in
    [k/15, (k+1)/15); the last bin also holds 1.0. Each bin is weighted by its
    share of examples.

Run `python metrics.py` to check everything against the hand-worked example.
"""
import numpy as np

N_BINS = 15      # number of confidence bins for ECE and reliability diagrams
FLOOR = 1e-12    # smallest probability allowed inside log(), avoids log(0) = -infinity


# =============================================================================
# 1. Logits to probabilities
# -----------------------------------------------------------------------------
# A model first outputs 10 raw scores (logits), one per class. Softmax turns
# them into probabilities that are positive and add up to 1.
#
# T is the temperature. We divide the logits by T before softmax:
#   T = 1  -> normal probabilities
#   T > 1  -> flatter probabilities (the model sounds less sure)
#   T < 1  -> sharper probabilities (the model sounds more sure)
# Dividing every score by the same T never changes which class is on top,
# which is why temperature scaling can't change accuracy.
# =============================================================================

def log_softmax(z, T=1.0):
    """Log-probabilities from logits, with temperature T."""
    z = np.asarray(z, dtype=np.float64) / T
    # Subtracting each row's max gives exactly the same result,
    # but stops exp() from overflowing on large logits.
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z, T=1.0):
    """Probabilities from logits, with temperature T."""
    return np.exp(log_softmax(z, T))


# =============================================================================
# 2. The scores
# -----------------------------------------------------------------------------
# accuracy: was the top guess right? Ignores how confident the model was.
# nll:      how much probability did the model give the CORRECT class?
#           -ln(p). 0.9 on the right class -> 0.11 (good); 0.01 -> 4.6 (bad).
#           Punishes confident mistakes very hard.
# brier:    squared error between the probabilities and the true answer
#           written as 1 for the correct class, 0 for the others.
# NLL and Brier reward being right AND being well calibrated, so they are not
# pure calibration metrics. That's why we also report ECE (block 3).
# =============================================================================

def accuracy(p, y):
    """Fraction of examples where the top class is the true class."""
    return float((np.argmax(p, axis=1) == y).mean())


def nll(p, y, floor=FLOOR):
    """Negative log-likelihood from probabilities: mean of -ln(p of the true class).

    Used for logistic regression and the ensemble, which only give probabilities.
    """
    p_true = np.asarray(p, dtype=np.float64)[np.arange(len(y)), y]
    return float(-np.log(np.clip(p_true, floor, None)).mean())


def nll_from_logits(z, y, T=1.0):
    """Negative log-likelihood straight from logits (optionally with temperature T).

    Used for the MLP. An overconfident MLP can give the true class a probability
    below 1e-12; clipping would hide exactly that overconfidence, so we skip
    probabilities and work from the logits directly.
    """
    return float(-log_softmax(z, T)[np.arange(len(y)), y].mean())


def brier(p, y):
    """Multiclass Brier score: sum over classes of (p - one_hot)^2, mean over examples."""
    p = np.asarray(p, dtype=np.float64)
    one_hot = np.eye(p.shape[1])[y]          # 1 for the true class, 0 elsewhere
    return float(((p - one_hot) ** 2).sum(axis=1).mean())


# =============================================================================
# 3. Calibration: reliability bins and ECE
# -----------------------------------------------------------------------------
# Calibrated = confidence matches accuracy. If a model says "80% sure" on 100
# images, about 80 should be right.
#
# We sort images into 15 bins by confidence (their highest probability), then
# for each bin compare average confidence with actual accuracy.
#   - reliability_bins() gives the per-bin numbers -> used for the diagram
#   - ece() adds up the gaps, weighted by how many images are in each bin
# Both use the same bins, so the diagram and the ECE number always agree.
# Small bins (a handful of images) are noisy, so we always report bin counts.
# =============================================================================

def reliability_bins(p, y, n_bins=N_BINS):
    """Count, accuracy and mean confidence for each bin (top label, equal-width bins)."""
    conf = np.asarray(p).max(axis=1)                      # confidence = top probability
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)   # bin index; 1.0 goes in the last bin
    counts = np.bincount(b, minlength=n_bins)             # images per bin
    safe = np.maximum(counts, 1)                          # empty bins would divide by zero
    acc = np.bincount(b, weights=correct, minlength=n_bins) / safe
    mean_conf = np.bincount(b, weights=conf, minlength=n_bins) / safe
    return {"counts": counts, "acc": acc, "conf": mean_conf,
            "edges": np.linspace(0, 1, n_bins + 1)}


def ece(p, y, n_bins=N_BINS):
    """Expected calibration error: |accuracy - confidence| per bin, weighted by the bin's share of examples.

    0 = perfectly calibrated. Note: a useless model that always says 10% for
    every class is also perfectly calibrated, so ECE must be read next to
    accuracy, NLL and Brier.
    """
    r = reliability_bins(p, y, n_bins)
    return float((r["counts"] / len(y) * np.abs(r["acc"] - r["conf"])).sum())


# =============================================================================
# 4. Bootstrap: is a difference real, or just luck?
# -----------------------------------------------------------------------------
# Our test set is one particular set of 10,000 images. With different images,
# every number would shift a little. The bootstrap estimates how much:
#   1. Make a "fake" test set by drawing 10,000 images from the real one
#      WITH replacement (some appear twice, some not at all).
#   2. Compute the metric on it.
#   3. Repeat 1,000 times. The middle 95% of the values is the interval.
#
# For comparing two models we compute the DIFFERENCE on the same fake test set
# each time (guideline: "use the same resamples for both methods").
#   - Interval entirely above or below 0 -> the difference is real.
#   - Interval includes 0 -> we can't claim a difference.
#
# This measures evaluation variability (which test images we had), not
# training variability (a different seed giving a different model).
# =============================================================================

def bootstrap_indices(n, n_boot=1000, seed=0):
    """Resample indices. Draw these ONCE and reuse them for every method."""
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


# =============================================================================
# 5. Self-test
# -----------------------------------------------------------------------------
# A tiny example small enough to check with pen and paper. If any function is
# ever changed by mistake, `python metrics.py` will fail here.
# =============================================================================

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