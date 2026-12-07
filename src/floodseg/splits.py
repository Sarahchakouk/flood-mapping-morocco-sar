# Train/val/test splits.
# Patches are cut from the full scenes, so a random split would put the same ground in train and test.
# Scenes whose footprints overlap are grouped together first. In this dataset that leaves one group
# per zone, which is too few for a scene-level split, so:
#   experiment A: each scene is cut into horizontal bands (70% train, 15% val, 15% test, 224 px gaps)
#   experiment B: one whole zone is the test set, the other four are split 80/20 into train/val
import itertools
import json
import random
from collections import defaultdict

import pandas as pd

from .config import CFG
from .data import zone_short


def make_records(scene_df):
    return [dict(scene_id=r.scene_id, zone=r.zone, H=int(r.H), W=int(r.W), roi=(0, int(r.H)),
                 bounds=r.bounds_ll, img_npy=r.img_npy, lab_npy=r.lab_npy, valid_npy=r.valid_npy,
                 pos_frac=float(r.pos_frac), group=None) for r in scene_df.itertuples()]


def overlap_frac(b1, b2):
    if b1 is None or b2 is None:
        return 0.0
    w = min(b1[2], b2[2]) - max(b1[0], b2[0])
    h = min(b1[3], b2[3]) - max(b1[1], b2[1])
    if w <= 0 or h <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return (w * h) / max(min(a1, a2), 1e-12)


def assign_groups(recs):
    # scenes whose footprints overlap end up in the same group (union-find)
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if CFG.OVERLAP_GROUPING:
        for i, j in itertools.combinations(range(len(recs)), 2):
            if overlap_frac(recs[i]["bounds"], recs[j]["bounds"]) > CFG.OVERLAP_THRESH:
                parent[find(i)] = find(j)
    for i, r in enumerate(recs):
        r["group"] = find(i)
    return recs


def split_groups(recs, val_frac, test_frac, seed=CFG.SEED):
    # returns None when there are not enough groups to split
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    by_zone = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_zone[r["zone"]][r["group"]].append(r)
    for z in sorted(by_zone):
        gids = sorted(by_zone[z])
        rng.shuffle(gids)
        n = len(gids)
        n_test = max(1, round(n * test_frac)) if (test_frac > 0 and n >= 3) else 0
        n_val = max(1, round(n * val_frac)) if (val_frac > 0 and n >= 3) else 0
        if n_test + n_val >= n:
            n_test, n_val = (1 if test_frac > 0 else 0), (1 if val_frac > 0 else 0)
        for k, g in enumerate(gids):
            split = "test" if k < n_test else "val" if k < n_test + n_val else "train"
            out[split] += by_zone[z][g]
    if (val_frac > 0 and not out["val"]) or (test_frac > 0 and not out["test"]) or not out["train"]:
        return None
    return out


def band_split(recs, fractions=(0.70, 0.15, 0.15)):
    # fallback split: horizontal bands of each scene (top = train, then val, then test)
    out = {"train": [], "val": [], "test": []}
    gap = CFG.PATCH_SIZE
    for r in recs:
        H = r["H"]
        c1 = int(H * fractions[0])
        c2 = int(H * (fractions[0] + fractions[1]))
        bands = {"train": (0, max(c1 - gap, 1)), "val": (c1, max(c2 - gap, c1 + 1)), "test": (c2, H)}
        if fractions[2] == 0:
            bands["val"] = (c1, H)
        for k, rr in bands.items():
            if k == "test" and fractions[2] == 0:
                continue
            out[k].append({**r, "roi": rr})
    return out


def describe_split(splits):
    rows = []
    for k in ("train", "val", "test"):
        rs = splits[k]
        rows.append(dict(split=k, scenes=len({r["scene_id"] for r in rs}), groups=len({r["group"] for r in rs}),
                         zones=", ".join(sorted({zone_short(r["zone"]) for r in rs})),
                         pixels_M=sum((r["roi"][1] - r["roi"][0]) * r["W"] for r in rs) / 1e6))
    return pd.DataFrame(rows)


def all_records(scene_df):
    return assign_groups(make_records(scene_df))


def split_experiment_A(recs):
    s = split_groups(recs, CFG.VAL_FRAC, CFG.TEST_FRAC)
    if s is None:
        print("Too few independent groups for a scene-level split -> horizontal band split (70/15/15).")
        return band_split(recs), True
    return s, False


def split_experiment_B(recs, hold):
    # also returns the largest footprint overlap between the test zone and the training zones (should be 0)
    test = [dict(r) for r in recs if r["zone"] == hold]
    rest = [r for r in recs if r["zone"] != hold]
    s = split_groups(rest, CFG.VAL_FRAC, 0.0)
    banded = False
    if s is None:
        s = band_split(rest, (0.80, 0.20, 0.0))
        banded = True
    s["test"] = test
    worst = max([overlap_frac(a["bounds"], b["bounds"]) for a in test for b in rest] + [0])
    assert not ({r["scene_id"] for r in test} & {r["scene_id"] for r in s["train"] + s["val"]})
    return s, banded, worst


def save_split(splits, path, banded):
    json.dump({k: [r["scene_id"] + (f"@{tuple(r['roi'])}" if banded else "") for r in v] for k, v in splits.items()},
              open(path, "w"), indent=1)
