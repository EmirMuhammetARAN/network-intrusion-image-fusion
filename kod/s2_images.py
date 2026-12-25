"""Step 2: turn every 32x24 traffic window into three 32x32 images (RGB, GAF, RP).

Output: cikti/images.npz and cikti/sonuclar/donusum_suresi.json
"""

import json
import time

import numpy as np
from pyts.image import GramianAngularField, RecurrencePlot

import config as C


def to_rgb(X):
    """Map flows to rows and features to columns: 8 features per channel, 4 pixels each."""
    n = len(X)
    img = X.reshape(n, C.WINDOW, 3, 8).transpose(0, 2, 1, 3)  # (n, 3, 32, 8)
    return np.repeat(img, 32 // 8, axis=3).astype(np.float32)  # (n, 3, 32, 32)


def channel_series(X):
    """One time series per channel: the mean of its 8 scaled features over the 32 flows."""
    return X.reshape(len(X), C.WINDOW, 3, 8).mean(axis=3).transpose(0, 2, 1)  # (n, 3, 32)


def to_gaf(X):
    """Gramian Angular Summation Field of each channel series."""
    s = channel_series(X)
    gaf = GramianAngularField(method="summation", sample_range=None)  # values already in [-1, 1]
    flat = gaf.fit_transform(2 * s.reshape(-1, C.WINDOW) - 1)  # phi = arccos(2x - 1)
    return flat.reshape(len(X), 3, C.WINDOW, C.WINDOW).astype(np.float32)


def to_rp(X, eps):
    """Recurrence plot of each channel series: 1 where |x_i - x_j| <= eps."""
    s = channel_series(X)
    rp = RecurrencePlot(threshold=eps)
    flat = rp.fit_transform(s.reshape(-1, C.WINDOW))
    return flat.reshape(len(X), 3, C.WINDOW, C.WINDOW).astype(np.float32)


def timed(fn, *args):
    """Return the result of `fn(*args)` and its run time in seconds."""
    t = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t


def main():
    d = np.load(C.WORK_DIR / "windows.npz")
    X = d["X"]
    times = {}
    rgb, times["RGB"] = timed(to_rgb, X)
    gaf, times["GAF"] = timed(to_gaf, X)
    rps = {}
    for eps in C.RP_EPS_GRID:
        rps[eps], t = timed(to_rp, X, eps)
        times[f"RP_eps{eps}"] = t
    ms = {k: 1000 * v / len(X) for k, v in times.items()}
    print("conversion time per window (ms):", ms)
    np.savez_compressed(
        C.WORK_DIR / "images.npz", RGB=rgb, GAF=gaf, **{f"RP_{eps}": v for eps, v in rps.items()}
    )
    (C.RES_DIR / "donusum_suresi.json").write_text(
        json.dumps({"n_windows": len(X), "total_s": times, "ms_per_window": ms}, indent=2)
    )


if __name__ == "__main__":
    main()
