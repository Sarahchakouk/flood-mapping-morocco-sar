"""Pixel metrics (paper Eq. 2-3): IoU, Dice, precision, recall on valid pixels only."""
import numpy as np
import torch


def cm_from_batch(logits, target, valid, thr):
    """Per-sample [TP, FP, FN, TN] counts."""
    pred = torch.sigmoid(logits.float()) > thr
    t, v = target > 0.5, valid > 0.5
    f = lambda m: m.sum((1, 2, 3))
    return torch.stack([f(pred & t & v), f(pred & ~t & v), f(~pred & t & v), f(~pred & ~t & v)], 1).double().cpu().numpy()


def cm_metrics(cm):
    tp, fp, fn, tn = [float(x) for x in cm]
    d = lambda a, b: a / b if b > 0 else float("nan")
    prec, rec = d(tp, tp + fp), d(tp, tp + fn)
    return dict(iou=d(tp, tp + fp + fn), dice=d(2 * tp, 2 * tp + fp + fn), precision=prec, recall=rec,
                f1=d(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) else float("nan"),
                accuracy=d(tp + tn, tp + fp + fn + tn),
                miou=np.nanmean([d(tp, tp + fp + fn), d(tn, tn + fp + fn)]),
                n_pos_true=tp + fn, n_pos_pred=tp + fp, n_valid=tp + fp + fn + tn)


def seg_scores(gt, pred, valid):
    """Scores for full-resolution boolean masks (used in Experiment 4)."""
    g, p = gt & valid, pred & valid
    tp, fp, fn = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
    return dict(IoU=tp / max(tp + fp + fn, 1), Dice=2 * tp / max(2 * tp + fp + fn, 1),
                Precision=tp / max(tp + fp, 1), Recall=tp / max(tp + fn, 1), TP=tp, FP=fp, FN=fn)


def patch_iou(gt, pred, valid):
    g, p = gt & valid, pred & valid
    u = (g | p).sum()
    return (g & p).sum() / u if u else float("nan")
