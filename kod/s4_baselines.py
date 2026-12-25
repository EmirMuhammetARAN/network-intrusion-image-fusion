"""Step 4: Random Forest and XGBoost on numeric statistics of the same windows and splits.

Each window (32 flows x 24 features) -> mean, std, min, max of every feature = 96 numbers.
Results: cikti/sonuclar/baseline_runs.json (resumable).
"""

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import config as C
from common import RunStore, class_weights, labels_for, load_windows, metrics


def window_stats(X):
    """Mean, std, min and max of every feature over the window."""
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)


def make_model(name, seed):
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed
        )
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )


def main():
    d = load_windows()
    F = window_stats(d["X"])
    store = RunStore("baseline_runs.json")
    for task in ["binary", "multi"]:
        k = 2 if task == "binary" else len(C.CLASSES)
        y = labels_for(task, d["y"])
        tr, te = d["split"] == "train", d["split"] == "test"
        sw = class_weights(y[tr], k)[y[tr]]
        for seed in C.SEEDS:
            for name in ["Random Forest", "XGBoost"]:
                key = f"{task}|{name}|{seed}"
                if store.done(key):
                    continue
                m = make_model(name, seed)
                t0 = time.perf_counter()
                if name == "XGBoost":
                    m.fit(F[tr], y[tr], sample_weight=sw)
                else:
                    m.fit(F[tr], y[tr])
                train_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                pred = m.predict(F[te])
                infer_ms = 1000 * (time.perf_counter() - t1) / te.sum()
                r = metrics(task, y[te], np.asarray(pred))
                r.update(
                    key=key, task=task, model=name, seed=seed, train_s=train_s, infer_ms=infer_ms
                )
                store.add(r)
                print(f"{key:30s} macroF1={r['macro_f1']:.4f} acc={r['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
