"""Training loop shared by all models (paper Section III-E, Table III).

Loss = weighted BCE (w+ = min(5, (1-p)/p)) + soft Dice, on valid pixels only.
AdamW (lr 3e-4, wd 1e-4; pretrained encoders x0.1), ReduceLROnPlateau x0.5 after 3 epochs,
early stopping after 10, max 40 epochs, fp16, grad clip 1.0, seed 42.
Checkpoints (last.pt / best.pt) are saved under CFG.RUNS_DIR/<exp_tag>/<model>/ so a run
resumes after a Colab disconnect.
"""
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .config import CFG, DEVICE, MODEL_LABELS, USE_AMP, set_seed
from .dataset import fit_norm, make_loaders, norm_from_json, norm_to_json
from .metrics import cm_from_batch, cm_metrics
from .models import build_model, count_params


def seg_loss(logits, target, valid, pos_weight=None):
    logits = logits.float()
    v = valid
    pw = None if pos_weight is None else torch.as_tensor([pos_weight], device=logits.device, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw)(logits, target)
    bce = (bce * v).sum() / v.sum().clamp(min=1.0)
    p = torch.sigmoid(logits)
    inter = (p * target * v).sum()
    den = (p * v).sum() + (target * v).sum()
    dice = 1 - (2 * inter + 1.0) / (den + 1.0)
    return CFG.BCE_W * bce + CFG.DICE_W * dice


def to_dev(b):
    return (b["image"].to(DEVICE, non_blocking=True), b["mask"].to(DEVICE, non_blocking=True),
            b["valid"].to(DEVICE, non_blocking=True))


@torch.no_grad()
def evaluate(model, loader, thr, pos_weight=None):
    model.eval()
    tot, per, ls, n = np.zeros(4), defaultdict(lambda: np.zeros(4)), 0.0, 0
    for b in loader:
        x, y, v = to_dev(b)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x)
        ls += seg_loss(logits, y, v, pos_weight).item() * x.size(0)
        n += x.size(0)
        cmb = cm_from_batch(logits, y, v, thr)
        tot += cmb.sum(0)
        for r, c in zip(b["rec_idx"].tolist(), cmb):
            per[r] += c
    return dict(loss=ls / max(n, 1), cm=tot, per_rec=dict(per))


@torch.no_grad()
def tune_threshold(model, loader, grid=np.round(np.arange(0.2, 0.81, 0.05), 2)):
    model.eval()
    cms = {t: np.zeros(4) for t in grid}
    for b in loader:
        x, y, v = to_dev(b)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            lg = model(x)
        for t in grid:
            cms[t] += cm_from_batch(lg, y, v, float(t)).sum(0)
    best = max(grid, key=lambda t: np.nan_to_num(cm_metrics(cms[t])["iou"]))
    return float(best), {float(t): cm_metrics(c)["iou"] for t, c in cms.items()}


@torch.no_grad()
def time_inference(model, loader, n_batches=8):
    """ms per patch after warm-up, with GPU synchronisation (Table VII)."""
    model.eval()
    batches = []
    for i, b in enumerate(loader):
        batches.append(b["image"].to(DEVICE))
        if i + 1 >= n_batches:
            break
    sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
        for x in batches[:2]:
            model(x)
        sync()
        t0 = time.perf_counter()
        for x in batches:
            model(x)
        sync()
        dt = time.perf_counter() - t0
    return 1000 * dt / sum(x.size(0) for x in batches)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def compute_pos_weight(train_ds):
    if CFG.POS_WEIGHT is None:
        return None
    if CFG.POS_WEIGHT != "auto":
        return float(CFG.POS_WEIGHT)
    pos = float((train_ds.pos_frac * train_ds.valid_frac).sum())
    tot = float(train_ds.valid_frac.sum())
    p = max(pos / max(tot, 1e-9), 1e-6)
    return float(np.clip((1 - p) / p, 1.0, CFG.POS_WEIGHT_MAX))


def plot_history(hist, title, path=None):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.6))
    for a, (col, name) in zip(ax, (("loss", "Loss (BCE+Dice)"), ("dice", "Dice"), ("iou", "IoU"))):
        a.plot(h.epoch, h[f"train_{col}"], label="train")
        a.plot(h.epoch, h[f"val_{col}"], label="val")
        a.set_title(name); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.show()


def run_dir(exp_tag, model_name):
    d = Path(CFG.RUNS_DIR) / exp_tag / model_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def train_and_evaluate(exp_tag, model_name, ds, dl, banded, c_in, perm_separate=False):
    rd = run_dir(exp_tag, model_name)
    res_path = rd / "result.json"
    if res_path.exists() and not CFG.FORCE_RETRAIN:
        print(f"[{exp_tag}/{model_name}] finished result found -> skipping training")
        return json.load(open(res_path))
    set_seed(CFG.SEED)
    model = build_model(model_name, c_in).to(DEVICE)
    pos_w = compute_pos_weight(ds["train"])
    groups = model.param_groups(CFG.LR) if hasattr(model, "param_groups") else [{"params": list(model.parameters()), "lr": CFG.LR}]
    opt = torch.optim.AdamW(groups, weight_decay=CFG.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=CFG.LR_FACTOR, patience=CFG.LR_PATIENCE)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    meta = dict(model=model_name, C=c_in, patch=CFG.PATCH_SIZE, exp=exp_tag)
    hist, best_iou, best_epoch, bad, start, t_train, finished = [], -1.0, -1, 0, 0, 0.0, False
    last_p, best_p = rd / "last.pt", rd / "best.pt"
    if last_p.exists() and not CFG.FORCE_RETRAIN:
        ck = torch.load(last_p, map_location="cpu", weights_only=False)
        if ck["meta"] == meta:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
            hist, best_iou, best_epoch, bad = ck["hist"], ck["best_iou"], ck["best_epoch"], ck["bad"]
            start, t_train, finished = ck["epoch"] + 1, ck["t_train"], ck["finished"]
            print(f"[{exp_tag}/{model_name}] RESUMED from epoch {start} (best val IoU {best_iou:.4f})")
        del ck
    fin_saved = finished
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"[{exp_tag}/{model_name}] params {count_params(model) / 1e6:.2f} M | pos_weight={pos_w} | "
          f"train patches/epoch {len(dl['train'].sampler)}")

    def save_last(epoch, fin=False):
        nonlocal fin_saved
        fin_saved = fin_saved or fin
        atomic_save(dict(meta=meta, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), hist=hist, best_iou=best_iou, best_epoch=best_epoch, bad=bad,
                         epoch=epoch, t_train=t_train, finished=fin), last_p)

    for epoch in range(start, 0 if finished else CFG.EPOCHS):
        t0 = time.time()
        model.train()
        ls, n, tcm = 0.0, 0, np.zeros(4)
        for b in tqdm(dl["train"], desc=f"{model_name} ep{epoch + 1}/{CFG.EPOCHS}", leave=False):
            x, y, v = to_dev(b)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(x)
            loss = seg_loss(logits, y, v, pos_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            ls += loss.item() * x.size(0)
            n += x.size(0)
            tcm += cm_from_batch(logits.detach(), y, v, CFG.THRESHOLD).sum(0)
        val = evaluate(model, dl["val"], CFG.THRESHOLD, pos_w)
        vm, tm = cm_metrics(val["cm"]), cm_metrics(tcm)
        v_iou = 0.0 if np.isnan(vm["iou"]) else vm["iou"]
        sched.step(v_iou)
        t_ep = time.time() - t0
        t_train += t_ep
        hist.append(dict(epoch=epoch + 1, train_loss=ls / n, val_loss=val["loss"], train_iou=tm["iou"], val_iou=vm["iou"],
                         train_dice=tm["dice"], val_dice=vm["dice"], lr=opt.param_groups[-1]["lr"], seconds=t_ep))
        improved = v_iou > best_iou + 1e-4
        if improved:
            best_iou, best_epoch, bad = v_iou, epoch + 1, 0
            atomic_save(dict(model=model.state_dict(), meta=meta, epoch=epoch + 1, val_iou=v_iou), best_p)
        else:
            bad += 1
        print(f"  ep {epoch + 1:3d} | loss {ls / n:.4f}/{val['loss']:.4f} | IoU {tm['iou']:.3f}/{vm['iou']:.3f} | "
              f"Dice {tm['dice']:.3f}/{vm['dice']:.3f} | lr {opt.param_groups[-1]['lr']:.1e} | {t_ep:.0f}s "
              f"{'*best*' if improved else ''}")
        stop = bad >= CFG.EARLY_STOP_PATIENCE
        if (epoch + 1) % CFG.SAVE_LAST_EVERY == 0 or stop or epoch + 1 == CFG.EPOCHS:
            save_last(epoch, fin=stop or epoch + 1 == CFG.EPOCHS)
        if stop:
            print(f"  early stopping at epoch {epoch + 1} (best epoch {best_epoch})")
            break
    if not fin_saved:
        save_last(len(hist) - 1, fin=True)

    model.load_state_dict(torch.load(best_p, map_location=DEVICE, weights_only=False)["model"])
    thr, thr_curve = CFG.THRESHOLD, None
    if CFG.TUNE_THRESHOLD_ON_VAL:
        thr, thr_curve = tune_threshold(model, dl["val"])
    te = evaluate(model, dl["test"], thr, pos_w)
    recs = ds["test"].records
    per_scene, per_zone = [], defaultdict(lambda: np.zeros(4))
    for ri, cm in te["per_rec"].items():
        per_scene.append(dict(scene_id=recs[ri]["scene_id"], zone=recs[ri]["zone"], **cm_metrics(cm), cm=cm.tolist()))
        per_zone[recs[ri]["zone"]] += cm
    result = dict(exp=exp_tag, model=model_name, params=count_params(model),
                  pretrained=bool(getattr(model, "pretrained", False)), train_seconds=t_train, epochs_run=len(hist),
                  best_epoch=best_epoch, best_val_iou=best_iou, infer_ms_per_patch=time_inference(model, dl["test"]),
                  peak_gpu_mb=(torch.cuda.max_memory_allocated() / 2 ** 20 if DEVICE.type == "cuda" else None),
                  batch_size=dl["train"].batch_size, threshold=thr, pos_weight=pos_w, banded_split=banded,
                  perm_water_separate=perm_separate, n_patches={k: len(v) for k, v in ds.items()},
                  test_loss=te["loss"], test=cm_metrics(te["cm"]), test_cm=te["cm"].tolist(),
                  per_zone={z: cm_metrics(c) for z, c in per_zone.items()}, per_scene=per_scene, history=hist,
                  thr_curve=thr_curve)
    json.dump(result, open(res_path, "w"), indent=1, default=float)
    plot_history(hist, f"{MODEL_LABELS[model_name]} - {exp_tag} (best epoch {best_epoch})", rd / "curves.png")
    t = result["test"]
    print(f"  TEST IoU {t['iou']:.4f} | Dice {t['dice']:.4f} | P {t['precision']:.4f} | R {t['recall']:.4f} | "
          f"{result['infer_ms_per_patch']:.1f} ms/patch")
    del model, opt
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_setting(exp_tag, splits, banded, c_in, models=None, batch_size=None):
    """Fit normalisation on the training split, then train/evaluate each model (or load its result)."""
    models = models or CFG.MODELS
    exp_dir = Path(CFG.RUNS_DIR) / exp_tag
    exp_dir.mkdir(parents=True, exist_ok=True)
    norm = fit_norm(splits["train"])
    json.dump(norm_to_json(norm), open(exp_dir / "norm.json", "w"))
    need = [m for m in models if CFG.FORCE_RETRAIN or not (exp_dir / m / "result.json").exists()]
    ds = dl = None
    if need:
        ds, dl = make_loaders(splits, norm, batch_size)
    results = {}
    for m in models:
        if m in need:
            results[m] = train_and_evaluate(exp_tag, m, ds, dl, banded, c_in)
        else:
            results[m] = json.load(open(exp_dir / m / "result.json"))
            print(f"[{exp_tag}/{m}] loaded finished result")
    return dict(splits=splits, banded=banded, norm=norm, results=results)


def load_setting(exp_tag, splits, banded, models=None):
    """Load finished results + normalisation of a setting without training."""
    models = models or CFG.MODELS
    exp_dir = Path(CFG.RUNS_DIR) / exp_tag
    return dict(splits=splits, banded=banded, norm=norm_from_json(json.load(open(exp_dir / "norm.json"))),
                results={m: json.load(open(exp_dir / m / "result.json")) for m in models
                         if (exp_dir / m / "result.json").exists()})


def load_best(exp_tag, name, c_in):
    m = build_model(name, c_in).to(DEVICE)
    ck = torch.load(Path(CFG.RUNS_DIR) / exp_tag / name / "best.pt", map_location=DEVICE, weights_only=False)
    m.load_state_dict(ck["model"])
    return m.eval()
