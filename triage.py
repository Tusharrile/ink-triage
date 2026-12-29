"""Route uncertain digit predictions to review and measure the trade-off."""

import argparse
import json
import unittest

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def split(y):
    pool, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                  stratify=y, random_state=42)
    train, validation = train_test_split(pool, test_size=0.25,
                                         stratify=y[pool], random_state=43)
    return train, validation, test


def cutoff(scores, target):
    """Largest observed threshold retaining at least target validation coverage."""
    if not 0 < target <= 1:
        raise ValueError("coverage must be in (0, 1]")
    return float(np.sort(scores)[-int(np.ceil(len(scores) * target))])


def summarize(y, probabilities, threshold):
    pred = probabilities.argmax(axis=1)
    keep = probabilities.max(axis=1) >= threshold
    errors = pred != y
    return {
        "total": len(y),
        "review": int((~keep).sum()),
        "coverage": float(keep.mean()),
        "accepted_errors": int(errors[keep].sum()),
        "accepted_accuracy": float(1 - errors[keep].mean()) if keep.any() else None,
        "review_by_digit": np.bincount(y[~keep], minlength=10).tolist(),
        "accepted_confusion": confusion_matrix(y[keep], pred[keep],
                                               labels=range(10)).tolist()
        if keep.any() else np.zeros((10, 10), dtype=int).tolist(),
    }


def predict(model, pixels, threshold):
    raw = np.asarray(pixels)
    if raw.shape != (8, 8) or raw.dtype.kind not in "uif":
        raise ValueError("expected an 8x8 numeric grid")
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 16:
        raise ValueError("pixel values must be finite and in [0, 16]")
    if raw.max() == raw.min():
        return {"action": "review", "reason": "no contrast"}
    scores = model.predict_proba(raw.reshape(1, -1))[0]
    return {"action": "accept" if scores.max() >= threshold else "review",
            "candidate": int(scores.argmax()), "score": float(scores.max())}


def shift(x, direction):
    """Move by one pixel without wrapping the cropped edge."""
    result = np.roll(x.reshape(-1, 8, 8), direction, axis=2)
    result[:, :, 0 if direction == 1 else -1] = 0
    return result.reshape(-1, 64)


def run(target=0.9, pixels=None):
    x, y = load_digits(return_X_y=True)
    train, validation, test = split(y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(x[train], y[train])
    scores = model.predict_proba(x[validation]).max(axis=1)
    threshold = cutoff(scores, target)
    if pixels is not None:
        return predict(model, pixels, threshold)
    baseline = KNeighborsClassifier(n_neighbors=3).fit(x[train], y[train])
    probs = model.predict_proba(x[test])
    # A fixed sensor offset simulates a one-column alignment error.
    shifted = shift(x[test], 1)
    drift = model.predict_proba(shifted)
    augmented = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    augmented.fit(np.vstack([x[train], shift(x[train], 1), shift(x[train], -1)]),
                  np.tile(y[train], 3))
    limit = cutoff(augmented.predict_proba(x[validation]).max(axis=1), target)
    return {
        "augmented_clean": summarize(y[test], augmented.predict_proba(x[test]), limit),
        "augmented_shift": summarize(y[test], augmented.predict_proba(shifted), limit),
        "split_sizes": [len(train), len(validation), len(test)],
        "threshold": threshold,
        "knn_accuracy": float(baseline.score(x[test], y[test])),
        "all": summarize(y[test], probs, 0),
        "selective": summarize(y[test], probs, threshold),
        "shifted": summarize(y[test], drift, threshold),
        "example": predict(model, x[test[0]].reshape(8, 8), threshold),
    }


class TestRouting(unittest.TestCase):
    def test_no_overlap(self):
        y = load_digits().target
        ids = np.concatenate(split(y))
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(y)))

    def test_ties(self):
        self.assertEqual(cutoff([0.2, 0.2, 0.8], 0.5), 0.2)

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            cutoff([0.1], 0)

    def test_all_review(self):
        report = summarize(np.array([1]), np.array([[0.6, 0.4]]), 0.9)
        self.assertIsNone(report["accepted_accuracy"])

    def test_invalid_input(self):
        for grid in [np.zeros(64), np.full((8, 8), np.nan), np.full((8, 8), 17)]:
            with self.assertRaises(ValueError):
                predict(None, grid, 0.9)

    def test_blank(self):
        self.assertEqual(predict(None, np.zeros((8, 8)), 0)["action"], "review")

    def test_pipeline(self):
        result = run()
        self.assertGreater(result["all"]["accepted_accuracy"], 0.9)
        self.assertGreater(result["selective"]["review"], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=float, default=0.9)
    parser.add_argument("--input", type=argparse.FileType("r"))
    args = parser.parse_args()
    grid = json.load(args.input) if args.input else None
    print(json.dumps(run(args.coverage, grid), indent=2))
