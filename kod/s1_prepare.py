"""Step 1: clean CICIDS2017 flows, split them in time order, scale, and cut 32-flow windows.

Output: cikti/windows.npz, cikti/pencere_listesi.csv and cikti/sonuclar/veri_istatistik.json
"""

import json

import numpy as np
import pandas as pd

import config as C

PROTO = {"tcp": 6, "udp": 17, "icmp": 1}


def load():
    """Read the required columns, encode the protocol and parse timestamps."""
    cols = ["flow_id", "Timestamp", "attack_label"] + C.FEATURES
    df = pd.read_parquet(C.RAW_FILE, columns=cols)
    df = df.rename(columns={"attack_label": "label"})
    df["protocol"] = df["protocol"].astype(str).str.lower().map(PROTO).fillna(0).astype(float)
    # Tuesday-Friday have minute resolution; flow_id keeps the file order within a minute.
    df["time"] = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True)
    return df


def fix_afternoon(df):
    """Shift 01:00-05:00 to 13:00-17:00: the source stores afternoon hours without AM/PM."""
    pm = df["time"].dt.hour < 8
    df.loc[pm, "time"] += pd.Timedelta(hours=12)
    return int(pm.sum())


def clean(df, stats):
    """Drop invalid rows and unused labels, then sort by time. Counts are written to `stats`."""
    stats["raw_rows"] = int(len(df))
    stats["raw_label_counts"] = df["label"].value_counts().to_dict()
    feats = df[C.FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    bad = feats.isna().any(axis=1)
    stats["dropped_nan_inf"] = int(bad.sum())
    stats["duplicate_feature_rows"] = int(
        df.loc[~bad].duplicated(subset=C.FEATURES + ["label"]).sum()
    )
    df = df.loc[~bad].copy()
    df[C.FEATURES] = feats.loc[~bad]
    df["category"] = df["label"].map(C.CATEGORY)
    stats["dropped_unused_labels"] = df.loc[df["category"].isna(), "label"].value_counts().to_dict()
    df = df.dropna(subset=["category"])
    return df.sort_values(["time", "flow_id"], kind="stable").reset_index(drop=True)


def time_split(df):
    """Split each original label chronologically into 70/15/15 train, val and test."""
    split = np.empty(len(df), dtype=object)
    for _, idx in df.groupby("label").indices.items():
        n = len(idx)
        a, b = int(n * C.SPLIT[0]), int(n * (C.SPLIT[0] + C.SPLIT[1]))
        split[idx[:a]], split[idx[a:b]], split[idx[b:]] = "train", "val", "test"
    df["split"] = split
    return df


def signed_log(x):
    """Compress heavy-tailed values while keeping their sign."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_windows(df, rng):
    """Consecutive, non-overlapping 32-flow windows; every window holds one label only."""
    v = signed_log(df[C.FEATURES].to_numpy(np.float64))
    tr = (df["split"] == "train").to_numpy()
    lo, hi = v[tr].min(0), v[tr].max(0)  # fit on training flows only
    v = np.clip((v - lo) / np.where(hi > lo, hi - lo, 1), 0, 1).astype(np.float32)

    flow_id = df["flow_id"].to_numpy()
    out = {k: [] for k in ["X", "y", "label", "split", "t0", "t1", "first_flow", "last_flow"]}
    for (label, split), idx in df.groupby(["label", "split"]).indices.items():
        n_win = len(idx) // C.WINDOW
        starts = np.arange(n_win) * C.WINDOW
        if label == "BENIGN" and n_win > C.BENIGN_CAP[split]:
            starts = np.sort(rng.choice(starts, C.BENIGN_CAP[split], replace=False))
        for s in starts:
            w = idx[s : s + C.WINDOW]
            out["X"].append(v[w])
            out["y"].append(C.CLASSES.index(C.CATEGORY[label]))
            out["label"].append(label)
            out["split"].append(split)
            out["t0"].append(str(df["time"].iat[w[0]]))
            out["t1"].append(str(df["time"].iat[w[-1]]))
            out["first_flow"].append(flow_id[w[0]])
            out["last_flow"].append(flow_id[w[-1]])
    X = np.stack(out["X"])
    arrays = {k: np.array(out[k]) for k in out if k != "X"}
    arrays["window_id"] = np.arange(len(X))
    return X, arrays, {"min": lo.tolist(), "max": hi.tolist()}


def save_window_list(arr):
    """Write the split, label, time range and first/last flow_id of every window to CSV."""
    pd.DataFrame(
        {
            "window_id": arr["window_id"],
            "split": arr["split"],
            "class": [C.CLASSES[i] for i in arr["y"]],
            "original_label": arr["label"],
            "is_attack": (arr["y"] > 0).astype(int),
            "start_time": arr["t0"],
            "end_time": arr["t1"],
            "first_flow_id": arr["first_flow"],
            "last_flow_id": arr["last_flow"],
        }
    ).to_csv(C.WORK_DIR / "pencere_listesi.csv", index=False, encoding="utf-8-sig")


def main():
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    stats = {}
    df = load()
    stats["afternoon_rows_shifted"] = fix_afternoon(df)
    df = clean(df, stats)
    df = time_split(df)
    stats["flows_per_category_split"] = (
        df.groupby(["category", "split"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    X, arr, scale = make_windows(df, rng)
    stats["windows_per_category_split"] = pd.crosstab(
        pd.Series(arr["y"]).map(lambda i: C.CLASSES[i]), arr["split"]
    ).to_dict(orient="index")
    stats["windows_total"] = int(len(X))
    stats["scale"] = scale
    stats["split_time_ranges"] = {
        s: [min(arr["t0"][arr["split"] == s]), max(arr["t1"][arr["split"] == s])]
        for s in ["train", "val", "test"]
    }
    save_window_list(arr)
    np.savez_compressed(C.WORK_DIR / "windows.npz", X=X, **arr)
    (C.RES_DIR / "veri_istatistik.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps({k: v for k, v in stats.items() if k != "scale"}, indent=2, default=str))


if __name__ == "__main__":
    main()
