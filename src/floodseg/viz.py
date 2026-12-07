"""Plotting helpers (SAR rendering, overlays, error maps, model comparisons)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .config import CFG, DEVICE, MODEL_COLORS, MODEL_LABELS
from .data import zone_short
from .metrics import patch_iou

MASK_COLORS = {0: (0.05, 0.05, 0.05), 1: (0.1, 0.45, 1.0), 2: (0.0, 0.85, 0.85), 255: (0.6, 0.6, 0.6)}
GT_COLOR, PRED_COLOR = (0.1, 0.45, 1.0), (1.0, 0.55, 0.0)
ERR_COLORS = {"TP": (0.1, 0.8, 0.2), "FP": (0.95, 0.1, 0.1), "FN": (0.1, 0.3, 1.0)}


def savefig(fig, out_dir, name, dpi=130):
    path = Path(out_dir) / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def stretch(a, valid=None, p=(2, 98)):
    v = a[valid] if valid is not None and valid.any() else a.ravel()
    lo, hi = np.percentile(v, p)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def sar_rgb(img, valid=None):
    g = stretch(img[0], valid)
    return np.stack([g, g, g], -1)


def sar_composite(img, valid=None):
    if img.shape[0] >= 2:
        return np.stack([stretch(img[0], valid), stretch(img[1], valid), stretch(img[0] - img[1], valid)], -1)
    return sar_rgb(img, valid)


def lab_to_rgb(lab):
    out = np.zeros(lab.shape + (3,), np.float32)
    for k, c in MASK_COLORS.items():
        out[lab == k] = c
    return out


def overlay(base_rgb, mask_bool, color=(0.1, 0.45, 1.0), alpha=0.5):
    out = base_rgb.copy()
    out[mask_bool] = (1 - alpha) * out[mask_bool] + alpha * np.array(color)
    return out


def downsample(arr, max_side=800):
    h, w = arr.shape[-2:]
    k = max(1, int(np.ceil(max(h, w) / max_side)))
    return arr[..., ::k, ::k]


def error_rgb(base, gt, pred, valid):
    """Green = correct water, red = false alarm, blue = missed water, black = outside the evaluated band."""
    out = base * 0.55 + 0.1
    for k, m in (("TP", pred & gt), ("FP", pred & ~gt), ("FN", ~pred & gt)):
        out[m & valid] = ERR_COLORS[k]
    out[~valid] = 0.0
    return out


def error_legend(fig):
    fig.legend(handles=[Patch(color=ERR_COLORS["TP"], label="TP"), Patch(color=ERR_COLORS["FP"], label="FP (false alarm)"),
                        Patch(color=ERR_COLORS["FN"], label="FN (missed)")], loc="lower center", ncol=3, fontsize=9)


def pick_vis_indices(ds, per_zone):
    zone_of = np.array([ds.records[w[0]]["zone"] for w in ds.windows])
    idxs = []
    for z in sorted(set(zone_of)):
        ok = np.flatnonzero((zone_of == z) & (ds.valid_frac >= 0.9) & (ds.pos_frac >= 0.02))
        if len(ok) == 0:
            ok = np.flatnonzero((zone_of == z) & (ds.valid_frac >= 0.5))
        if len(ok) == 0:
            continue
        order = ok[np.argsort(ds.pos_frac[ok])]
        pick = (np.unique(np.linspace(0, len(order) - 1, per_zone + 2)[1:-1].round().astype(int))
                if len(order) > per_zone else range(len(order)))
        idxs += [int(order[k]) for k in pick]
    return idxs


def plot_side_by_side(ds, idxs, probs, thr, title=""):
    """Fig. 2: one row per patch, columns = SAR, GT overlay, then the error map of each model."""
    models = list(probs)
    ncol = 2 + len(models)
    fig, axes = plt.subplots(len(idxs), ncol, figsize=(3.3 * ncol, 3.1 * len(idxs)), squeeze=False)
    for r, i in enumerate(idxs):
        raw = ds.get_raw(i)
        valid, gt = raw["valid"], raw["lab"] == 1
        base = sar_rgb(raw["img"], valid)
        a = axes[r]
        a[0].imshow(base); a[0].set_title(f"SAR ({raw['scene']})", fontsize=9)
        a[1].imshow(overlay(base, gt & valid, GT_COLOR)); a[1].set_title("reference overlay", fontsize=9)
        for k, name in enumerate(models):
            pred = probs[name][r] > thr[name]
            a[2 + k].imshow(error_rgb(base, gt, pred, valid))
            a[2 + k].set_title(f"{MODEL_LABELS[name]}\nIoU {patch_iou(gt, pred, valid):.2f}", fontsize=9)
        for x in a:
            x.axis("off")
        a[0].text(-0.03, 0.5, zone_short(raw["zone"]), transform=a[0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle(title, y=1.0)
    error_legend(fig)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_confusion(results, pos_name="water"):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.3))
    for ax, (m, r) in zip(np.atleast_1d(axes), results.items()):
        tp, fp, fn, tn = r["test_cm"]
        cm = np.array([[tn, fp], [fn, tp]], float)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j] / 1e6:.2f} M\n({100 * share:.1f}%)", ha="center", va="center",
                        color="white" if share > 0.5 else "black")
        ax.set_xticks([0, 1], ["pred bg", f"pred {pos_name}"])
        ax.set_yticks([0, 1], ["true bg", f"true {pos_name}"])
        ax.set_title(MODEL_LABELS[m])
    plt.tight_layout()
    return fig


def grouped_bars(ax, data, labels_x, title, ylabel, ylim=None):
    models = list(data)
    n = len(models)
    w = 0.8 / n
    x = np.arange(len(labels_x))
    for k, m in enumerate(models):
        xs = x + k * w - 0.4 + w / 2
        ax.bar(xs, data[m], w, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        for xi, v in zip(xs, data[m]):
            if np.isfinite(v):
                ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels_x)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    if ylim:
        ax.set_ylim(*ylim)
