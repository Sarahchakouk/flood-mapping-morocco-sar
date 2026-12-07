"""Inference helpers, result tables, thresholding baselines, bootstrap and error analysis."""
import cv2
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.warp import Resampling, reproject

from .config import CFG, DEVICE, MODEL_LABELS, USE_AMP


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_probs(model, ds, idxs):
    x = torch.stack([ds[i]["image"] for i in idxs]).to(DEVICE)
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
        lg = model(x)
    return torch.sigmoid(lg.float())[:, 0].cpu().numpy()


@torch.no_grad()
def predict_mask(model, img, valid, norm, thr, batch=16):
    """Tile a full scene into non-overlapping 224 px patches and return a boolean water mask."""
    P = CFG.PATCH_SIZE
    C, H, W = img.shape
    x = np.clip(img, norm["lo"][:, None, None], norm["hi"][:, None, None])
    x = (x - norm["mean"][:, None, None]) / norm["std"][:, None, None] * valid[None]
    Hp, Wp = -(-H // P) * P, -(-W // P) * P
    xp = np.zeros((C, Hp, Wp), np.float32)
    xp[:, :H, :W] = x
    tiles = [(y, xx) for y in range(0, Hp, P) for xx in range(0, Wp, P)]
    out = np.zeros((Hp, Wp), bool)
    for s in range(0, len(tiles), batch):
        sub = tiles[s:s + batch]
        xb = torch.from_numpy(np.stack([xp[:, y:y + P, xx:xx + P] for y, xx in sub])).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            lg = model(xb)
        pr = (torch.sigmoid(lg.float())[:, 0] > thr).cpu().numpy()
        for (y, xx), p in zip(sub, pr):
            out[y:y + P, xx:xx + P] = p
    return out[:H, :W] & valid


# --------------------------------------------------------------------------- export
def export_run(run, out_dir, prefix=""):
    """Write each model's result JSON, per-scene metrics and training history into results/<exp>/logs/."""
    import json
    from pathlib import Path
    out_dir = Path(out_dir) / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m, r in run["results"].items():
        slim = {k: v for k, v in r.items() if k not in ("per_scene", "history")}
        json.dump(slim, open(out_dir / f"{prefix}{m}_result.json", "w"), indent=1, default=float)
        pd.DataFrame(r["per_scene"]).drop(columns=["cm"], errors="ignore").to_csv(
            out_dir / f"{prefix}{m}_per_scene_metrics.csv", index=False)
        pd.DataFrame(r["history"]).to_csv(out_dir / f"{prefix}{m}_training_history.csv", index=False)


# --------------------------------------------------------------------------- tables
def summarize(results):
    """Test metrics per model (pooled pixels + per-image IoU mean/std): Table IV."""
    rows = []
    for m, r in results.items():
        t = r["test"]
        ps = pd.DataFrame(r["per_scene"])
        rows.append({"model": MODEL_LABELS[m], "IoU": t["iou"], "Dice": t["dice"], "Precision": t["precision"],
                     "Recall": t["recall"], "F1": t["f1"], "Pixel acc.": t["accuracy"], "mIoU(2 cls)": t["miou"],
                     "IoU per image (mean)": ps.iou.mean(), "IoU per image (std)": ps.iou.std(),
                     "n test scenes": len(ps), "threshold": r["threshold"], "pretrained": r["pretrained"]})
    return pd.DataFrame(rows).set_index("model")


def per_zone_table(results, metrics=("iou", "dice", "precision", "recall")):
    """Per-zone test metrics: Table V."""
    return pd.DataFrame({(MODEL_LABELS[m], k): {z: v[k] for z, v in r["per_zone"].items()}
                         for m, r in results.items() for k in metrics})


def cost_table(runs):
    """Parameters, training time, inference time and peak memory averaged over runs: Table VII."""
    recs = []
    for tag, d in runs.items():
        for m, r in d["results"].items():
            recs.append(dict(tag=tag, model=m, params_M=r["params"] / 1e6, train_min=r["train_seconds"] / 60,
                             infer_ms=r["infer_ms_per_patch"], peak_gpu_mb=r["peak_gpu_mb"]))
    df = pd.DataFrame(recs)
    out = df.groupby("model").agg(params_M=("params_M", "first"), train_min=("train_min", "mean"),
                                  infer_ms_per_patch=("infer_ms", "mean"), peak_gpu_GB=("peak_gpu_mb", lambda x: x.mean() / 1024),
                                  n_runs=("tag", "count"))
    out.index = [MODEL_LABELS[m] for m in out.index]
    return out, df


# --------------------------------------------------------------------------- thresholding baselines (Table IX)
def otsu_threshold(x, bins=256):
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    s = np.cumsum(h * c)
    m0, m1 = s / np.maximum(w0, 1), (s[-1] - s) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def fit_vv_thresholds(records, per_scene=10000, seed=0):
    """Otsu threshold and IoU-maximising threshold on VV, fitted on training pixels only."""
    rng = np.random.default_rng(seed)
    vv, gt = [], []
    for rec in records:
        img = np.load(rec["img_npy"], mmap_mode="r")
        lab = np.load(rec["lab_npy"], mmap_mode="r")
        valid = np.load(rec["valid_npy"], mmap_mode="r")
        r0, r1 = rec["roi"]
        ok = np.flatnonzero(np.asarray(valid[r0:r1]).ravel())
        if ok.size == 0:
            continue
        ok = rng.choice(ok, size=min(per_scene, ok.size), replace=False)
        vv.append(np.asarray(img[0, r0:r1]).ravel()[ok])
        gt.append(np.asarray(lab[r0:r1]).ravel()[ok] == 1)
    vv, gt = np.concatenate(vv), np.concatenate(gt)
    t_otsu = otsu_threshold(vv)
    grid = np.linspace(np.percentile(vv, 1), np.percentile(vv, 60), 80)
    iou = [((vv < t) & gt).sum() / max(((vv < t) | gt).sum(), 1) for t in grid]
    return t_otsu, float(grid[int(np.argmax(iou))])


def patch_counts(gt, pred, valid):
    g, p = gt & valid, pred & valid
    return np.array([(g & p).sum(), (p & ~g).sum(), (g & ~p).sum()], np.int64)


ERROR_CATS = ["FN thin water (<5 px)", "FN wide water", "FP near water (<=5 px)", "FP far from water"]


def error_cats(gt, pred, valid, thin_px=5, near_px=5):
    """Split errors into missed thin water, missed wide water, false alarms near / far from water."""
    g, p = gt & valid, pred & valid
    wide = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin_px,) * 2)).astype(bool)
    near = cv2.dilate(g.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near_px + 1,) * 2)).astype(bool)
    fn, fp = g & ~p, p & ~g
    return np.array([(fn & ~wide).sum(), (fn & wide).sum(), (fp & near).sum(), (fp & ~near).sum()], np.int64)


def iou_of(c):
    return c[..., 0] / np.maximum(c.sum(-1), 1)


def bootstrap_scenes(counts, scene_of, n_boot=2000, seed=0):
    """Percentile bootstrap over test scenes. counts: {method: (n_patches, 3) [TP, FP, FN]}."""
    scenes = sorted(set(scene_of))
    sidx = [np.flatnonzero(scene_of == s) for s in scenes]
    sc = {k: np.stack([c[ix].sum(0) for ix in sidx]) for k, c in counts.items()}
    bi = np.random.default_rng(seed).integers(0, len(scenes), (n_boot, len(scenes)))
    boot = {k: iou_of(sc[k][bi].sum(1)) for k in counts}
    rows = []
    for k, c in counts.items():
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append({"method": k, "pooled IoU": iou_of(c.sum(0)), "95% CI low": lo, "95% CI high": hi,
                     "scene-mean IoU": iou_of(sc[k]).mean()})
    return pd.DataFrame(rows).set_index("method"), boot


def paired_differences(boot, pairs):
    rows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"A": a, "B": b, "IoU(A) - IoU(B)": d.mean(), "95% CI low": lo, "95% CI high": hi,
                     "P(A > B)": (d > 0).mean(), "difference clear?": "yes" if lo > 0 or hi < 0 else "no (CI includes 0)"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- permanent water (Experiment 4)
def jrc_permanent_mask(jrc_path, bounds_ll, H, W, occ_threshold=15, dilate_px=3):
    """Reproject JRC Global Surface Water occurrence onto the scene grid; >= threshold, dilated = permanent."""
    l, b, r, t = bounds_ll
    dst_transform = rasterio.transform.from_bounds(l, b, r, t, W, H)
    with rasterio.open(jrc_path) as sj:
        src = sj.read(1).astype(np.float32)
        if sj.nodata is not None:
            src[src == sj.nodata] = np.nan
        occ = np.full((H, W), np.nan, np.float32)
        reproject(src, occ, src_transform=sj.transform, src_crs=sj.crs, dst_transform=dst_transform,
                  dst_crs="EPSG:4326", resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    perm = np.nan_to_num(occ, nan=0.0) >= occ_threshold
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
        perm = cv2.dilate(perm.astype(np.uint8), k).astype(bool)
    return perm, occ
