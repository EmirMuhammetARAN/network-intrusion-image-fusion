"""Step 3: train the single-image CNNs, the three fusion models and the ablation models.

Every run: Adam, lr 1e-3, batch 32, 30 epochs, class-weighted cross-entropy,
the epoch with the best validation macro F1 is evaluated on the test set.
Results: cikti/sonuclar/cnn_runs.json (resumable).
"""

import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

import config as C
from common import RunStore, class_weights, labels_for, load_windows, metrics
from models import FusionNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_eval(images, y, split, branches, mode, task, seed):
    """Train one model, restore its best validation epoch and return the test metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    k = 2 if task == "binary" else len(C.CLASSES)
    yy = labels_for(task, y)
    idx = {s: np.where(split == s)[0] for s in ["train", "val", "test"]}
    xs = {s: [torch.from_numpy(images[b][i]).to(DEVICE) for b in branches] for s, i in idx.items()}
    ys = {s: torch.from_numpy(yy[i]).to(DEVICE) for s, i in idx.items()}

    model = FusionNet(len(branches), k, mode).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    w = torch.tensor(class_weights(yy[idx["train"]], k), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)

    def predict(s):
        model.eval()
        preds, weights = [], []
        with torch.no_grad():
            for i in range(0, len(ys[s]), 1024):
                preds.append(model([x[i : i + 1024] for x in xs[s]]).argmax(1))
                if model.last_weights is not None:
                    weights.append(model.last_weights)
        p = torch.cat(preds).cpu().numpy()
        return p, (torch.cat(weights).cpu().numpy() if weights else None)

    n = len(ys["train"])
    best, best_state, best_epoch = -1, None, 0
    t0 = time.perf_counter()
    for epoch in range(C.EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, C.BATCH):
            b = perm[i : i + C.BATCH]
            opt.zero_grad()
            loss = loss_fn(model([x[b] for x in xs["train"]]), ys["train"][b])
            loss.backward()
            opt.step()
        score = f1_score(ys["val"].cpu().numpy(), predict("val")[0], average="macro")
        if score > best:
            best, best_epoch = score, epoch + 1
            best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
    train_s = time.perf_counter() - t0

    model.load_state_dict(best_state)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    pred, weights = predict("test")
    infer_ms = 1000 * (time.perf_counter() - t1) / len(pred)
    out = metrics(task, ys["test"].cpu().numpy(), pred)
    out.update(val_macro_f1=best, best_epoch=best_epoch, train_s=train_s, infer_ms=infer_ms)
    if weights is not None:
        yt = y[idx["test"]]
        out["mean_weights_by_class"] = {
            C.CLASSES[c]: weights[yt == c].mean(0).tolist() for c in np.unique(yt)
        }
    return out


def run(store, images, d, name, branches, mode, task, seed):
    """Train and store one configuration unless it is already in the result store."""
    key = f"{task}|{name}|{seed}"
    if store.done(key):
        return
    r = train_eval(images, d["y"], d["split"], branches, mode, task, seed)
    r.update(key=key, task=task, model=name, branches=branches, mode=mode, seed=seed)
    store.add(r)
    print(
        f"{key:40s} test macroF1={r['macro_f1']:.4f} acc={r['accuracy']:.4f} "
        f"epoch={r['best_epoch']} {r['train_s']:.0f}s",
        flush=True,
    )


def main():
    print("device:", DEVICE)
    d = load_windows()
    img = np.load(C.WORK_DIR / "images.npz")
    images = {"RGB": img["RGB"], "GAF": img["GAF"]}
    store = RunStore("cnn_runs.json")

    # 1) choose the RP threshold on the validation set (multi-class, seed 0)
    for eps in C.RP_EPS_GRID:
        images[f"RP_{eps}"] = img[f"RP_{eps}"]
        run(store, images, d, f"RP_eps{eps}", [f"RP_{eps}"], "adaptive", "multi", 0)
    val = {
        eps: next(r["val_macro_f1"] for r in store.runs if r["key"] == f"multi|RP_eps{eps}|0")
        for eps in C.RP_EPS_GRID
    }
    eps = max(val, key=val.get)
    images["RP"] = images[f"RP_{eps}"]
    (C.RES_DIR / "rp_esik.json").write_text(
        json.dumps({"val_macro_f1": val, "chosen": eps}, indent=2)
    )
    print("RP threshold:", eps, val)

    # 2) single-image CNNs and the three fusion methods, binary and multi-class
    models = [
        ("RGB + CNN", ["RGB"], "adaptive"),
        ("GAF + CNN", ["GAF"], "adaptive"),
        ("RP + CNN", ["RP"], "adaptive"),
        ("Concatenation Fusion", ["RGB", "GAF", "RP"], "concat"),
        ("Equal Weight Fusion", ["RGB", "GAF", "RP"], "equal"),
        ("Adaptive Fusion", ["RGB", "GAF", "RP"], "adaptive"),
    ]
    for task in ["binary", "multi"]:
        for seed in C.SEEDS:
            for name, br, mode in models:
                run(store, images, d, name, br, mode, task, seed)

    # 3) ablation: adaptive fusion with two of the three branches (multi-class)
    for seed in C.SEEDS:
        for br in (["RGB", "GAF"], ["RGB", "RP"], ["GAF", "RP"]):
            run(store, images, d, "Adaptive " + "+".join(br), br, "adaptive", "multi", seed)


if __name__ == "__main__":
    main()
