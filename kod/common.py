"""Data loading, metrics and result storage shared by the training scripts."""

import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config as C


def load_windows():
    d = np.load(C.WORK_DIR / "windows.npz")
    return {k: d[k] for k in d.files}


def labels_for(task, y):
    """binary: 0 = Normal, 1 = attack. multi: the 7 categories."""
    return (y > 0).astype(np.int64) if task == "binary" else y.astype(np.int64)


def class_weights(y, k):
    """Inverse-frequency class weights: n / (k * n_class)."""
    counts = np.bincount(y, minlength=k).astype(float)
    return len(y) / (k * np.maximum(counts, 1))


def metrics(task, y_true, y_pred):
    k = 2 if task == "binary" else len(C.CLASSES)
    avg = "binary" if task == "binary" else "macro"
    normal = y_true == 0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fpr": float((y_pred[normal] != 0).mean()),  # Normal windows flagged as attack
        "per_class_f1": f1_score(
            y_true, y_pred, average=None, labels=list(range(k)), zero_division=0
        ).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(k))).tolist(),
    }


class RunStore:
    """Append-only JSON store so an interrupted experiment resumes where it stopped."""

    def __init__(self, name):
        self.path = C.RES_DIR / name
        self.runs = json.loads(self.path.read_text()) if self.path.exists() else []

    def done(self, key):
        return any(r["key"] == key for r in self.runs)

    def add(self, run):
        self.runs.append(run)
        self.path.write_text(json.dumps(self.runs, indent=1))
