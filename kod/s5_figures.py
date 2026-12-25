"""Step 5: figures and summary tables (mean +- std over seeds) for the report.

Output: cikti/sekiller/*.png and cikti/sonuclar/tablolar.json
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

import config as C
from common import load_windows
from s2_images import channel_series

TEAL, FILL, INK = "#16897b", "#e8f4f2", "#1d3a5c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def flow_chart(boxes, name):
    fig, ax = plt.subplots(figsize=(11.5, 1.9))
    ax.set_xlim(0, len(boxes))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, text in enumerate(boxes):
        ax.add_patch(
            FancyBboxPatch(
                (i + 0.06, 0.2),
                0.88,
                0.6,
                boxstyle="round,pad=0.01,rounding_size=0.03",
                fc=FILL,
                ec=TEAL,
                lw=1.5,
            )
        )
        ax.text(i + 0.5, 0.5, text, ha="center", va="center", color=INK, fontsize=12)
        if i:
            ax.annotate(
                "",
                xy=(i + 0.06, 0.5),
                xytext=(i - 0.06, 0.5),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.5),
            )
    save(fig, name)


def gaf_rgb(g):  # [-1, 1] -> [0, 1], channels last
    return ((g + 1) / 2).transpose(1, 2, 0)


def pick_windows(d):
    """First test window of each class: a real, reproducible example."""
    te = np.where(d["split"] == "test")[0]
    return {c: te[d["y"][te] == i][0] for i, c in enumerate(C.CLASSES)}


def example_figures(d, img, eps):
    picks = pick_windows(d)
    w = picks["DDoS"]
    rgb, gaf, rp = img["RGB"][w], img["GAF"][w], img[f"RP_{eps}"][w]
    s = channel_series(d["X"][w : w + 1])[0]
    names = ["R: boyut / hacim", "G: zamansal", "B: protokol / bağlantı"]
    cmaps = ["Reds", "Greens", "Blues"]

    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    for c in range(3):
        ax[c].imshow(rgb[c], cmap=cmaps[c], vmin=0, vmax=1)
        ax[c].set_title(names[c], fontsize=10)
    ax[3].imshow(rgb.transpose(1, 2, 0))
    ax[3].set_title("RGB görüntü (32×32×3)", fontsize=10)
    for a in ax:
        a.set_xlabel("özellik sütunu")
        a.set_ylabel("akış (zaman)")
        a.set_xticks([])
        a.set_yticks([])
    save(fig, "sekil4_rgb.png")

    for kind, im, fname in [("GAF", gaf, "sekil5_gaf.png"), ("RP", rp, "sekil6_rp.png")]:
        fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw={"width_ratios": [1.6, 1, 1]})
        for c, col in enumerate(["#c0392b", "#27ae60", "#2e6fb7"]):
            ax[0].plot(s[c], color=col, label=names[c].split(":")[0] + " kanal ortalaması")
        ax[0].set_xlabel("akış sırası (t)")
        ax[0].set_ylabel("ölçeklenmiş değer")
        ax[0].legend(fontsize=7)
        ax[0].set_title("Pencerenin 3 zaman serisi", fontsize=10)
        ax[1].imshow(im[1], cmap="viridis" if kind == "GAF" else "binary")
        ax[1].set_title(f"{kind} – G kanalı", fontsize=10)
        ax[2].imshow(gaf_rgb(im) if kind == "GAF" else im.transpose(1, 2, 0))
        ax[2].set_title(f"{kind} – 3 kanal birlikte", fontsize=10)
        for a in ax[1:]:
            a.set_xlabel("j")
            a.set_ylabel("i", rotation=0, labelpad=8)
            a.set_xticks([])
            a.set_yticks([])
        save(fig, fname)

    fig, ax = plt.subplots(len(C.CLASSES), 3, figsize=(5.4, 12.5))
    for r, c in enumerate(C.CLASSES):
        w = picks[c]
        ims = [
            img["RGB"][w].transpose(1, 2, 0),
            gaf_rgb(img["GAF"][w]),
            img[f"RP_{eps}"][w].transpose(1, 2, 0),
        ]
        for k, im in enumerate(ims):
            ax[r, k].imshow(im)
            ax[r, k].set_xticks([])
            ax[r, k].set_yticks([])
            if r == 0:
                ax[r, k].set_title(["RGB", "GAF", "RP"][k])
        ax[r, 0].set_ylabel(f"{c}\n#{d['window_id'][w]}", fontsize=9)
    save(fig, "sekil10_ornekler.png")
    return {
        c: {
            "window_id": int(d["window_id"][w]),
            "label": str(d["label"][w]),
            "t0": str(d["t0"][w]),
            "t1": str(d["t1"][w]),
        }
        for c, w in picks.items()
    }


def agg(runs, task, model, field):
    v = [r[field] for r in runs if r["task"] == task and r["model"] == model]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else None


def tables(cnn, base):
    """Aggregate all runs over seeds."""
    allr = cnn + base
    fields = ["accuracy", "precision", "recall", "f1", "macro_f1", "fpr", "train_s", "infer_ms"]
    models = [
        "Random Forest",
        "XGBoost",
        "RGB + CNN",
        "GAF + CNN",
        "RP + CNN",
        "Concatenation Fusion",
        "Equal Weight Fusion",
        "Adaptive Fusion",
        "Adaptive RGB+GAF",
        "Adaptive RGB+RP",
        "Adaptive GAF+RP",
    ]
    out = {
        t: {m: {f: agg(allr, t, m, f) for f in fields} for m in models} for t in ["binary", "multi"]
    }
    for t in ["binary", "multi"]:
        for m in models:
            pcs = [r["per_class_f1"] for r in allr if r["task"] == t and r["model"] == m]
            if pcs:
                out[t][m]["per_class_f1"] = np.mean(pcs, 0).tolist()
    ws = [
        r["mean_weights_by_class"]
        for r in cnn
        if r["task"] == "multi" and r["model"] == "Adaptive Fusion"
    ]
    out["weights"] = {c: np.mean([w[c] for w in ws], 0).tolist() for c in C.CLASSES}
    return out


def confusion_fig(cnn):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 2.1]})
    for a, task, labels in [(ax[0], "binary", ["Normal", "Saldırı"]), (ax[1], "multi", C.CLASSES)]:
        r = next(
            r
            for r in cnn
            if r["task"] == task and r["model"] == "Adaptive Fusion" and r["seed"] == 0
        )
        cm = np.array(r["confusion"])
        a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                a.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cm[i, j] > 0.6 * cm[i].sum() else "black",
                )
        a.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        a.set_yticks(range(len(labels)), labels)
        a.set_xlabel("Tahmin")
        a.set_ylabel("Gerçek")
        a.set_title(
            ("İkili" if task == "binary" else "Çok sınıflı") + " – Adaptive Fusion (seed 0)"
        )
    save(fig, "sekil9_karisiklik.png")


def weights_fig(tab):
    w = np.array([tab["weights"][c] for c in C.CLASSES])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    left = np.zeros(len(C.CLASSES))
    for k, (name, col) in enumerate(zip(["RGB", "GAF", "RP"], ["#c0392b", "#16897b", "#2e6fb7"])):
        ax.barh(C.CLASSES, w[:, k], left=left, color=col, label=name)
        for i, v in enumerate(w[:, k]):
            if v > 0.07:
                ax.text(
                    left[i] + v / 2,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
        left += w[:, k]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("ortalama füzyon ağırlığı (test, 3 seed)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "sekil11_agirliklar.png")


def main():
    d = load_windows()
    img = np.load(C.WORK_DIR / "images.npz")
    eps = json.loads((C.RES_DIR / "rp_esik.json").read_text())["chosen"]
    cnn = json.loads((C.RES_DIR / "cnn_runs.json").read_text())
    base = json.loads((C.RES_DIR / "baseline_runs.json").read_text())

    flow_chart(
        [
            "Ham CSV\nkontrolü",
            "Eksik / sonsuz\ndeğerler",
            "Etiket içinde\nzamana göre ayırma",
            "Eğitimde\nölçekleme",
            "Her kümede\npencereleme",
        ],
        "sekil2_veri_hazirlama.png",
    )
    examples = example_figures(d, img, eps)
    confusion_fig(cnn)
    tab = tables(cnn, base)
    weights_fig(tab)
    tab["examples"] = examples
    tab["rp_eps"] = eps
    (C.RES_DIR / "tablolar.json").write_text(json.dumps(tab, indent=1))
    for t in ["binary", "multi"]:
        print("==", t)
        for m, v in tab[t].items():
            if v["macro_f1"]:
                print(
                    f"  {m:24s} acc={v['accuracy'][0]:.4f} "
                    f"macroF1={v['macro_f1'][0]:.4f}±{v['macro_f1'][1]:.4f} "
                    f"fpr={v['fpr'][0]:.4f} n={v['macro_f1'][2]}"
                )


if __name__ == "__main__":
    main()
