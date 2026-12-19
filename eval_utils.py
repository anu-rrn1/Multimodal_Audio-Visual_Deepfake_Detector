"""
Data splitting, threshold selection and evaluation metrics.

The functions in this module depend only on NumPy and scikit-learn and are
shared by audio_visual_detector.py and finetune_backbone.py.

Conventions
    Binary labels are 0 for real (RealVideo-RealAudio) and 1 for fake (any
    manipulation). A video is classified as fake if its predicted probability
    P(fake) is greater than or equal to the threshold.

    Macro metrics average the real and fake classes equally. They are the
    primary metrics, because accuracy and fake-class metrics are dominated by
    the majority class at a ratio of approximately 1:42.
"""
import re
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

CATEGORY_TO_LABEL = {
    "RealVideo-RealAudio": 0,
    "RealVideo-FakeAudio": 1,
    "FakeVideo-RealAudio": 2,
    "FakeVideo-FakeAudio": 3,
}

_ID_RE = re.compile(r"^id\d+$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Identity-grouped splits
# ---------------------------------------------------------------------------

def parse_identity(path):
    """Return the identity of a video from its path.

    The expected layout is
    <root>/<category>/<ethnicity>/<gender>/<idXXXXX>/<file>.mp4. The name of the
    parent directory is returned if no identity folder is found.
    """
    parts = re.split(r"[\\/]+", path)
    ids = [p for p in parts[:-1] if _ID_RE.match(p)]
    if ids:
        return ids[-1].lower()
    return parts[-2].lower() if len(parts) >= 2 else path


def make_grouped_splits(labels4, groups, test_frac=0.2, n_folds=5, seed=42):
    """Create a held-out test set and cross-validation folds grouped by identity.

    Splits are stratified by the four-way category. Returns
    (dev_idx, test_idx, folds), where folds is a list of (train_idx, val_idx)
    pairs. All indices refer to the input arrays.
    """
    labels4 = np.asarray(labels4)
    groups = np.asarray(groups)
    idx = np.arange(len(labels4))

    n_outer = max(2, int(round(1.0 / test_frac)))
    outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(outer.split(idx, labels4, groups))

    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for tr, va in inner.split(dev_idx, labels4[dev_idx], groups[dev_idx]):
        folds.append((dev_idx[tr], dev_idx[va]))

    # verify that identities do not overlap between splits
    assert not (set(groups[dev_idx]) & set(groups[test_idx])), "identity leak dev/test"
    for tr, va in folds:
        assert not (set(groups[tr]) & set(groups[va])), "identity leak train/val"
    return dev_idx, test_idx, folds


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _counts(y, pred, w=None):
    """Return the (optionally weighted) counts TP, TN, FP and FN; fake is positive."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    tp = w[(y == 1) & (pred == 1)].sum()   # fake classified as fake
    tn = w[(y == 0) & (pred == 0)].sum()   # real classified as real
    fp = w[(y == 0) & (pred == 1)].sum()   # real classified as fake
    fn = w[(y == 1) & (pred == 0)].sum()   # fake classified as real
    return tp, tn, fp, fn


def _safe(a, b):
    """Return a / b, or 0 if the denominator is not positive."""
    return float(a / b) if b > 0 else 0.0


def metrics_from_preds(y, pred, w=None):
    """Compute accuracy, macro and per-class metrics from binary predictions."""
    tp, tn, fp, fn = _counts(y, pred, w)
    p_fake, r_fake = _safe(tp, tp + fp), _safe(tp, tp + fn)
    p_real, r_real = _safe(tn, tn + fn), _safe(tn, tn + fp)
    f1_fake = _safe(2 * p_fake * r_fake, p_fake + r_fake)
    f1_real = _safe(2 * p_real * r_real, p_real + r_real)
    return {
        "accuracy": _safe(tp + tn, tp + tn + fp + fn),
        "balanced_accuracy": (r_fake + r_real) / 2,
        "macro_precision": (p_fake + p_real) / 2,
        "macro_recall": (r_fake + r_real) / 2,
        "macro_f1": (f1_fake + f1_real) / 2,
        "precision_real": p_real, "recall_real": r_real, "f1_real": f1_real,
        "precision_fake": p_fake, "recall_fake": r_fake, "f1_fake": f1_fake,
        "tp": float(tp), "tn": float(tn), "fp": float(fp), "fn": float(fn),
    }


def full_report(y, p, threshold):
    """Evaluate the probabilities `p` at a fixed threshold.

    Metrics are reported for the natural class distribution and for a
    class-balanced view in which both classes have equal total weight. The
    latter estimates the metrics on a balanced test set without subsampling.
    AUC and average precision are also included.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    n0, n1 = max((y == 0).sum(), 1), max((y == 1).sum(), 1)
    w_bal = np.where(y == 0, 0.5 / n0, 0.5 / n1)
    out = {
        "threshold": float(threshold),
        "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "ap_fake": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "ap_real": float(average_precision_score(1 - y, 1 - p)) if len(np.unique(y)) == 2 else float("nan"),
        "natural": metrics_from_preds(y, pred),
        "class_balanced": metrics_from_preds(y, pred, w_bal),
    }
    return out


KEY4 = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def format_report(rep, title=""):
    """Format the output of `full_report` as text."""
    lines = []
    if title:
        lines.append(title)
    lines.append(f"  threshold={rep['threshold']:.4f} | n_real={rep['n_real']} n_fake={rep['n_fake']} | "
                 f"AUC={rep['auc']:.4f} AP(fake)={rep['ap_fake']:.4f} AP(real)={rep['ap_real']:.4f}")
    for view in ("natural", "class_balanced"):
        m = rep[view]
        lines.append(
            f"  [{view:>14}] Acc={m['accuracy']:.4f} BalAcc={m['balanced_accuracy']:.4f} | "
            f"Macro P={m['macro_precision']:.4f} R={m['macro_recall']:.4f} F1={m['macro_f1']:.4f} | "
            f"Real P/R={m['precision_real']:.3f}/{m['recall_real']:.3f} "
            f"Fake P/R={m['precision_fake']:.3f}/{m['recall_fake']:.3f}")
    m = rep["natural"]
    lines.append(f"  confusion (natural): TN(real ok)={int(m['tn'])} FP(real->fake)={int(m['fp'])} "
                 f"FN(fake->real)={int(m['fn'])} TP(fake ok)={int(m['tp'])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------

def candidate_thresholds(p, n=2000):
    """Return candidate thresholds: quantiles of `p`, their midpoints, and 0.5."""
    p = np.asarray(p, dtype=float)
    q = np.unique(np.quantile(p, np.linspace(0, 1, n)))
    mids = (q[:-1] + q[1:]) / 2 if len(q) > 1 else q
    return np.unique(np.concatenate([q, mids, [0.5]]))


def select_threshold(y, p, target=0.80, objective="macro_f1", view="natural"):
    """Select the decision threshold from validation predictions.

    A threshold is feasible if accuracy, macro precision, macro recall and
    macro F1 are all at least `target`. Among the feasible thresholds, the one
    that maximises `objective` is selected: 'macro_f1' uses macro F1 and
    'min_metric' uses the smallest of the four metrics. If no threshold is
    feasible, the one that maximises the smallest metric is returned and
    `feasible` is set to False.

    Returns the threshold and a dictionary describing the selection.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    w = None
    if view == "class_balanced":
        n0, n1 = max((y == 0).sum(), 1), max((y == 1).sum(), 1)
        w = np.where(y == 0, 0.5 / n0, 0.5 / n1)

    best = None
    rows = []
    for t in candidate_thresholds(p):
        m = metrics_from_preds(y, (p >= t).astype(int), w)
        vals = np.array([m[k] for k in KEY4])
        rows.append((t, vals.min(), m["macro_f1"], bool((vals >= target).all()), m))

    feas = [r for r in rows if r[3]]
    if feas:
        key = (lambda r: (r[2], r[1])) if objective == "macro_f1" else (lambda r: (r[1], r[2]))
        best = max(feas, key=key)
        lo, hi = min(r[0] for r in feas), max(r[0] for r in feas)
    else:
        best = max(rows, key=lambda r: (r[1], r[2]))
        lo = hi = float("nan")
    t, _, _, ok, m = best
    info = {"threshold": float(t), "feasible": ok, "view": view, "objective": objective,
            "target": target, "feasible_range": [float(lo), float(hi)],
            **{k: m[k] for k in KEY4}}
    return float(t), info
