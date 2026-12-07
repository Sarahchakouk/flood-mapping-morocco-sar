# Normalisation, augmentation and the patch dataset used for training and evaluation.
import random

import albumentations as A
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import CFG, DEVICE


def fit_norm(records, n_per_scene=100000, seed=CFG.SEED):
    # clip to the 1st/99th percentile, then mean/std; fitted on training scenes only
    rng = np.random.default_rng(seed)
    samples = []
    for rec in records:
        img = np.load(rec["img_npy"], mmap_mode="r")
        valid = np.load(rec["valid_npy"], mmap_mode="r")
        r0, r1 = rec["roi"]
        idx = np.flatnonzero(valid[r0:r1].ravel())
        if idx.size == 0:
            continue
        idx = rng.choice(idx, size=min(n_per_scene, idx.size), replace=False)
        samples.append(np.asarray(img[:, r0:r1]).reshape(img.shape[0], -1)[:, idx])
    s = np.concatenate(samples, 1)
    lo, hi = np.percentile(s, CFG.NORM_CLIP_PERCENTILES, axis=1)
    sc = np.clip(s, lo[:, None], hi[:, None])
    return dict(lo=lo.astype(np.float32), hi=hi.astype(np.float32),
                mean=sc.mean(1).astype(np.float32), std=(sc.std(1) + 1e-6).astype(np.float32))


def norm_to_json(n):
    return {k: v.tolist() for k, v in n.items()}


def norm_from_json(d):
    return {k: np.asarray(v, np.float32) for k, v in d.items()}


def build_augmentations():
    return A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), translate_percent=(-0.05, 0.05), p=0.3)])


class PatchDataset(Dataset):
    # 224x224 windows over the cached scenes; each record only covers its own rows (roi)

    def __init__(self, records, norm, mode, augment=False):
        self.records, self.norm, self.mode, self.augment = records, norm, mode, augment
        self.P = CFG.PATCH_SIZE
        self.stride = CFG.TRAIN_STRIDE if mode == "train" else self.P
        self._mm = {}
        self.aug = build_augmentations() if augment else None
        self.windows, self.pos_frac, self.valid_frac = [], [], []
        for ri, rec in enumerate(records):
            for (y, x) in self._grid(rec):
                lab, valid = self._labels(rec, y, x)
                vf, nv = float(valid.mean()), int(valid.sum())
                if mode == "train" and vf < CFG.MIN_VALID_FRAC:
                    continue
                if mode != "train" and nv == 0:
                    continue
                self.windows.append((ri, y, x))
                self.valid_frac.append(vf)
                self.pos_frac.append(float(((lab == 1) & valid).sum() / max(nv, 1)))
        self.pos_frac, self.valid_frac = np.array(self.pos_frac), np.array(self.valid_frac)
        assert self.windows, f"No usable patches for mode={mode}."

    def _grid(self, rec):
        r0, r1 = rec["roi"]
        P, W = self.P, rec["W"]
        if self.mode == "train":
            ys = list(range(r0, max(r1 - P, r0) + 1, self.stride))
            xs = list(range(0, max(W - P, 0) + 1, self.stride))
            if ys[-1] + P < r1 and r1 - P >= r0:
                ys.append(r1 - P)
            if xs[-1] + P < W and W - P >= 0:
                xs.append(W - P)
        else:
            ys, xs = list(range(r0, r1, P)), list(range(0, W, P))
        return [(y, x) for y in ys for x in xs]

    def _get(self, path):
        if path not in self._mm:
            self._mm[path] = np.load(path, mmap_mode="r")
        return self._mm[path]

    def _crop(self, arr, y, x):
        H, W = arr.shape[-2:]
        P = self.P
        y1, x1 = min(y + P, H), min(x + P, W)
        out = np.zeros(arr.shape[:-2] + (P, P), arr.dtype)
        out[..., :y1 - y, :x1 - x] = arr[..., y:y1, x:x1]
        return out

    def _labels(self, rec, y, x):
        lab = self._crop(self._get(rec["lab_npy"]), y, x)
        valid = self._crop(self._get(rec["valid_npy"]), y, x).astype(bool)
        r0, r1 = rec["roi"]
        rows = np.arange(y, y + self.P)
        valid &= ((rows >= r0) & (rows < r1))[:, None]
        if CFG.PERM_WATER_POLICY == "ignore":
            valid &= (lab != 2)
        return lab, valid

    def get_raw(self, i):
        ri, y, x = self.windows[i]
        rec = self.records[ri]
        img = self._crop(self._get(rec["img_npy"]), y, x).astype(np.float32)
        lab, valid = self._labels(rec, y, x)
        return dict(img=img, lab=lab, valid=valid, zone=rec["zone"], scene=rec["scene_id"], rec_idx=ri, yx=(y, x))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        raw = self.get_raw(i)
        n = self.norm
        x = np.clip(raw["img"], n["lo"][:, None, None], n["hi"][:, None, None])
        x = (x - n["mean"][:, None, None]) / n["std"][:, None, None]
        valid = raw["valid"]
        x = x * valid[None]
        tgt = (raw["lab"] == 1).astype(np.float32)
        v = valid.astype(np.float32)
        if self.augment:
            res = self.aug(image=x.transpose(1, 2, 0).astype(np.float32), masks=[tgt, v])
            x = res["image"].transpose(2, 0, 1)
            tgt, v = res["masks"]
            C = x.shape[0]
            # small random shift and scale per channel, for calibration differences between acquisitions
            x = (x + np.random.normal(0, 0.05, (C, 1, 1))) * (1 + np.random.normal(0, 0.05, (C, 1, 1)))
            x = x * (v[None] > 0.5)
            tgt = (tgt > 0.5).astype(np.float32) * (v > 0.5)
            v = (v > 0.5).astype(np.float32)
        return dict(image=torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                    mask=torch.from_numpy(np.ascontiguousarray(tgt, dtype=np.float32))[None],
                    valid=torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[None],
                    rec_idx=raw["rec_idx"], widx=i)


def seed_worker(worker_id):
    s = (torch.initial_seed() + worker_id) % 2 ** 32
    np.random.seed(s)
    random.seed(s)
    info = torch.utils.data.get_worker_info()
    if info is not None and getattr(info.dataset, "aug", None) is not None:
        try:
            info.dataset.aug.set_random_seed(int(s))
        except Exception:
            pass


def make_loaders(splits, norm, batch_size=None):
    bs = batch_size or CFG.BATCH_SIZE
    ds = {"train": PatchDataset(splits["train"], norm, "train", augment=True),
          "val": PatchDataset(splits["val"], norm, "eval"),
          "test": PatchDataset(splits["test"], norm, "eval")}
    w = 1.0 + CFG.POS_OVERSAMPLE * (ds["train"].pos_frac >= 0.01)
    n_samp = min(len(ds["train"]), CFG.MAX_TRAIN_PATCHES_PER_EPOCH or len(ds["train"]))
    g = torch.Generator()
    g.manual_seed(CFG.SEED)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), n_samp, replacement=True, generator=g)
    kw = dict(num_workers=CFG.NUM_WORKERS, pin_memory=DEVICE.type == "cuda", worker_init_fn=seed_worker,
              persistent_workers=CFG.NUM_WORKERS > 0)
    dl = {"train": DataLoader(ds["train"], bs, sampler=sampler, drop_last=n_samp > bs, **kw),
          "val": DataLoader(ds["val"], bs, shuffle=False, **kw),
          "test": DataLoader(ds["test"], bs, shuffle=False, **kw)}
    return ds, dl
