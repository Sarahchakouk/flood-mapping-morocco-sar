"""Data loading and preprocessing (paper Sections III-A and III-B).

Pipeline: extract the Zenodo archive -> pair each Sentinel-1 image with its WaterMask ->
technical checks -> resolve mask values -> convert to dB, flag invalid pixels, fill them
with the band median -> cache every scene as .npy (img / lab / valid).
"""
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from tqdm.auto import tqdm

from .config import CFG

ZONE_LABELS = {1: "Zone 1 - Ksar El Kebir", 2: "Zone 2 - Al Wahda", 3: "Zone 3 - SMBA",
               4: "Zone 4 - Gharb", 5: "Zone 5 - Bin El Ouidane"}
STOP_TOKENS = {"s1", "watermask", "mask", "floodmask", "label", "labels", "flood2026", "flood", "water",
               "gt", "sar", "img", "image", "tif", "tiff"}


# --------------------------------------------------------------------------- archive
def extract_archive(zip_path=CFG.ZIP_PATH, extract_dir=CFG.EXTRACT_DIR):
    """Extract the dataset zip once (a marker file skips re-extraction)."""
    extract_dir = Path(extract_dir)
    marker = extract_dir / ".extracted_ok"
    if marker.exists():
        print("Already extracted ->", extract_dir)
        return extract_dir
    assert Path(zip_path).exists(), f"ZIP not found: {zip_path} (see data/README.md)"
    shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for m in tqdm(zf.infolist(), desc="extracting"):
            zf.extract(m, extract_dir)
    marker.touch()
    print("Extracted to", extract_dir)
    return extract_dir


# --------------------------------------------------------------------------- naming
def detect_zone(text):
    t = text.lower().replace("-", "_")
    m = re.search(r"zone\s*_?\s*(\d+)", t)
    if m:
        n = int(m.group(1))
        return ZONE_LABELS.get(n, f"Zone {n}")
    if "ksar" in t:
        return ZONE_LABELS[1]
    if "gharb" in t:
        return ZONE_LABELS[4]
    if "ouidane" in t or "ouidan" in t:
        return ZONE_LABELS[5]
    return "Unknown"


def zone_short(z):
    m = re.search(r"Zone (\d+)", z)
    return f"Z{m.group(1)}" if m else "ZX"


def name_tokens(stem):
    return [t for t in re.split(r"[^a-z0-9]+", stem.lower()) if t and t not in STOP_TOKENS]


def classify_file(p, root):
    rel = str(p.relative_to(root)).lower()
    name = p.name.lower()
    if "mask" in name or "label" in name:
        return "mask"
    if name.startswith("s1") or "sentinel" in name:
        return "image"
    if "mask" in rel or "label" in rel:
        return "mask"
    if "image" in rel or "sar" in rel or "s1" in rel:
        return "image"
    return "unknown"


def pair_files(images, masks, root):
    zone_of = lambda p: detect_zone(str(p.relative_to(root)))
    key_of = lambda p: "_".join(name_tokens(p.stem))
    by_key = defaultdict(list)
    for m in masks:
        by_key[(zone_of(m), key_of(m))].append(m)
    used, pairs = set(), []
    for im in sorted(images):
        cands = [m for m in by_key.get((zone_of(im), key_of(im)), []) if m not in used]
        if cands:
            if len(cands) > 1:
                cands.sort(key=lambda m: -len(set(m.parent.parts) & set(im.parent.parts)))
            m = cands[0]
            used.add(m)
            pairs.append((im, m, "exact" if len(cands) == 1 else "exact_multi"))
    paired = {a for a, _, _ in pairs}
    left_i = [i for i in images if i not in paired]
    left_m = [m for m in masks if m not in used]
    for im in left_i:                                     # fuzzy fallback (flagged)
        ti = set(name_tokens(im.stem))
        scored = []
        for m in left_m:
            if m in used or zone_of(m) != zone_of(im):
                continue
            tm = set(name_tokens(m.stem))
            if ti and tm:
                scored.append((len(ti & tm) / len(ti | tm), m))
        scored.sort(key=lambda s: -s[0])
        if scored and scored[0][0] >= 0.6 and (len(scored) == 1 or scored[0][0] - scored[1][0] > 0.15):
            used.add(scored[0][1])
            pairs.append((im, scored[0][1], f"fuzzy({scored[0][0]:.2f})"))
    paired = {a for a, _, _ in pairs}
    return pairs, [i for i in images if i not in paired], [m for m in masks if m not in used]


def discover_pairs(root):
    """Return a DataFrame with one row per image/mask pair and a stable scene_id (Z1_000, ...)."""
    root = Path(root)
    tifs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".tif", ".tiff"))
    assert tifs, "No GeoTIFFs found."
    kinds = {p: classify_file(p, root) for p in tifs}
    images = [p for p, k in kinds.items() if k == "image"]
    masks = [p for p, k in kinds.items() if k == "mask"]
    pairs, un_i, un_m = pair_files(images, masks, root)
    print(f"images: {len(images)} | masks: {len(masks)} | paired: {len(pairs)} | "
          f"unmatched images: {len(un_i)} | unmatched masks: {len(un_m)}")
    for p in un_i[:10]:
        print("  image without mask (excluded):", p.relative_to(root))
    df = pd.DataFrame([{"zone": detect_zone(str(i.relative_to(root))), "image_path": str(i), "mask_path": str(m),
                        "match_type": t, "image_name": i.name, "mask_name": m.name} for i, m, t in pairs])
    df = df.sort_values(["zone", "image_name"]).reset_index(drop=True)
    df["scene_id"] = [f"{zone_short(z)}_{k:03d}" for z, k in zip(df.zone, df.groupby("zone").cumcount())]
    return df


# --------------------------------------------------------------------------- checks
def scan_pair(row):
    r = {}
    with rasterio.open(row.image_path) as si, rasterio.open(row.mask_path) as sm:
        arr = si.read().astype(np.float64)
        r.update(C=si.count, H=si.height, W=si.width, img_dtype=si.dtypes[0], img_nodata=si.nodata,
                 crs=str(si.crs) if si.crs else None, descriptions=list(si.descriptions),
                 res=tuple(round(x, 6) for x in si.res),
                 bounds_ll=(transform_bounds(si.crs, "EPSG:4326", *si.bounds) if si.crs else None))
        nod = si.nodata
        fin = np.isfinite(arr)
        r["n_nan"] = int(np.isnan(arr).sum())
        ok = fin & ((arr != nod) if (nod is not None and np.isfinite(nod)) else True)
        r["band_mean"] = [float(arr[b][ok[b]].mean()) if ok[b].any() else np.nan for b in range(si.count)]
        m = sm.read(1)
        r.update(mask_count=sm.count, mask_dtype=sm.dtypes[0], mask_nodata=sm.nodata,
                 same_shape=(sm.height, sm.width) == (si.height, si.width),
                 same_crs=(str(sm.crs) == str(si.crs)))
        mv = m[~np.isnan(m)] if m.dtype.kind == "f" else m
        u, c = np.unique(mv, return_counts=True)
        r["mask_values"] = {float(a) if m.dtype.kind == "f" else int(a): int(b) for a, b in zip(u[:50], c[:50])}
        r["mask_n_unique"] = int(len(u))
    return r


def scan_pairs(pairs_df):
    scan = [scan_pair(r) for r in tqdm(pairs_df.itertuples(), total=len(pairs_df), desc="scanning")]
    df = pd.concat([pairs_df, pd.DataFrame(scan)], axis=1)
    print("Channels:", dict(Counter(df.C)), "| CRS:", dict(Counter(df.crs.astype(str))),
          "| pixel size:", dict(Counter(df.res.astype(str))))
    print(f"Sizes H {df.H.min()}-{df.H.max()}, W {df.W.min()}-{df.W.max()} | NaN pixels: {df.n_nan.sum()}")
    if not df.same_shape.all():
        print(f"  ! {(~df.same_shape).sum()} pairs with different image/mask shape (re-aligned)")
    return df


def resolve_mask_semantics(scan_df):
    """Decide which mask value is water/flood, background and ignore."""
    counts = Counter()
    for d in scan_df.mask_values:
        counts.update(d)
    nodata_values = {float(x) for x in scan_df.mask_nodata.dropna().unique()}
    vals = sorted(counts)
    if len(vals) > 20 or scan_df.mask_n_unique.max() > 20:
        raise ValueError("Masks look continuous; categorical masks expected.")
    ignore = list(CFG.IGNORE_VALUES) if CFG.IGNORE_VALUES is not None else []
    if CFG.IGNORE_VALUES is None:
        ignore += [v for v in vals if v in nodata_values]
        if 255 in vals and len(vals) > 2 and 255 not in ignore:
            ignore.append(255)
    remaining = [v for v in vals if v not in ignore]
    perm = list(CFG.PERM_WATER_VALUES or [])
    if CFG.FLOOD_VALUES is not None:
        flood = list(CFG.FLOOD_VALUES)
    else:
        cand = [v for v in remaining if v not in perm]
        if len(cand) == 2:
            flood = [max(cand)]
        elif len(cand) == 1:
            flood = [max(cand)] if cand[0] != 0 else []
        else:
            raise AssertionError(f"3+ mask classes, set CFG.FLOOD_VALUES. Values: {dict(counts)}")
    bg = list(CFG.BG_VALUES) if CFG.BG_VALUES is not None else [v for v in remaining if v not in flood and v not in perm]
    sem = dict(flood=flood, perm=perm, bg=bg, ignore=ignore,
               mode="flood+permanent_water" if perm else "binary_water_or_flood")
    assert sem["flood"], "No positive class value found in the masks."
    return sem, counts


def band_names(scan_df):
    first = scan_df.iloc[0]
    sel_idx = list(range(int(scan_df.C.min()))) if CFG.BANDS is None else [b - 1 for b in CFG.BANDS]
    descs = list(first.descriptions)
    names = [descs[i] for i in sel_idx] if all(descs[i] for i in sel_idx) else [f"band{i + 1}" for i in sel_idx]
    return sel_idx, names


# --------------------------------------------------------------------------- preprocessing
def decide_unit(sample):
    if CFG.INPUT_UNIT != "auto":
        return CFG.INPUT_UNIT
    sample = sample[np.isfinite(sample) & (sample > -1000)]
    if sample.size == 0:
        return "raw"
    lo, hi = np.percentile(sample, [0.5, 99.5])
    if -90 < lo < 0 and hi < 60:
        return "dB"
    if lo >= 0 and hi <= 20:
        return "linear"
    return "raw"


def read_mask_aligned(mask_path, si):
    with rasterio.open(mask_path) as sm:
        m = sm.read(1).astype(np.float32)
        same_grid = (sm.height, sm.width) == (si.height, si.width) and np.allclose(
            list(sm.transform)[:6], list(si.transform)[:6], atol=1e-9 + 1e-3 * abs(si.transform.a))
        if same_grid:
            return m, "same grid"
        if sm.crs and si.crs:
            dst = np.full((si.height, si.width), np.nan, np.float32)
            reproject(m, dst, src_transform=sm.transform, src_crs=sm.crs, dst_transform=si.transform, dst_crs=si.crs,
                      resampling=Resampling.nearest, src_nodata=sm.nodata, dst_nodata=np.nan)
            return dst, "reprojected (nearest)"
        if (sm.height, sm.width) != (si.height, si.width):
            return cv2.resize(m, (si.width, si.height), interpolation=cv2.INTER_NEAREST), "resized (nearest)"
        return m, "same shape"


def mask_to_codes(m, sem):
    """0 = background, 1 = water/flood, 2 = permanent water, 255 = ignore."""
    lab = np.full(m.shape, 255, np.uint8)
    for v in sem["bg"]:
        lab[m == v] = 0
    for v in sem["perm"]:
        lab[m == v] = 2
    for v in sem["flood"]:
        lab[m == v] = 1
    return lab


def load_scene(row, sem, sel_idx):
    with rasterio.open(row.image_path) as si:
        img = si.read().astype(np.float32)[sel_idx]
        nod = si.nodata
        valid = np.isfinite(img).all(0)
        if nod is not None and np.isfinite(nod):
            valid &= (img != nod).all(0)
        unit = decide_unit(img[:, valid].ravel()[::97])
        if unit == "linear":
            valid &= (img > 0).all(0)
            img = 10.0 * np.log10(np.clip(img, 1e-6, None))
        elif unit == "raw":
            valid &= ~(img == 0).all(0)
        if unit in ("linear", "dB"):
            lo, hi = CFG.DB_VALID_RANGE
            valid &= ((img >= lo) & (img <= hi)).all(0)
        if CFG.ADD_VV_VH_DIFF_CHANNEL and img.shape[0] == 2 and unit in ("dB", "linear"):
            img = np.concatenate([img, img[:1] - img[1:2]], 0)
        for c in range(img.shape[0]):                   # fill invalid pixels with the band median
            fill = np.median(img[c][valid]) if valid.any() else 0.0
            img[c] = np.where(valid, img[c], fill)
        m, note = read_mask_aligned(row.mask_path, si)
    lab = mask_to_codes(m, sem)
    valid &= (lab != 255)
    return dict(img=img.astype(np.float32), lab=lab, valid=valid, unit=unit, mask_note=note)


def build_cache(scan_df, sem, sel_idx, cache_dir=CFG.CACHE_DIR, n_sample=20000, seed=CFG.SEED):
    """Preprocess every scene to .npy and return (scene_df, eda_samples)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, eda = [], {z: {"bg": [], "fl": []} for z in scan_df.zone.unique()}
    for r in tqdm(list(scan_df.itertuples()), desc="preprocess + cache"):
        s = load_scene(r, sem, sel_idx)
        base = cache_dir / r.scene_id
        np.save(f"{base}_img.npy", s["img"])
        np.save(f"{base}_lab.npy", s["lab"])
        np.save(f"{base}_valid.npy", s["valid"])
        lab, valid, img = s["lab"], s["valid"], s["img"]
        nv = max(int(valid.sum()), 1)
        l, b, rr, t = r.bounds_ll if r.bounds_ll is not None else (np.nan,) * 4
        rows.append(dict(scene_id=r.scene_id, zone=r.zone, image_name=r.image_name, H=img.shape[1], W=img.shape[2],
                         C=img.shape[0], unit=s["unit"], mask_note=s["mask_note"], valid_frac=valid.mean(),
                         pos_frac=float(((lab == 1) & valid).sum() / nv),
                         perm_frac=float(((lab == 2) & valid).sum() / nv),
                         bounds_l=l, bounds_b=b, bounds_r=rr, bounds_t=t,
                         img_npy=f"{base}_img.npy", lab_npy=f"{base}_lab.npy", valid_npy=f"{base}_valid.npy"))
        for key, code in (("fl", 1), ("bg", 0)):
            idx = np.flatnonzero(((lab == code) & valid).ravel())
            if idx.size:
                idx = rng.choice(idx, size=min(n_sample, idx.size), replace=False)
                eda[r.zone][key].append(img.reshape(img.shape[0], -1)[:, idx])
    scene_df = pd.DataFrame(rows)
    scene_df.to_csv(cache_dir / "scenes_preprocessed.csv", index=False)
    return scene_df, eda


def load_scene_table(cache_dir=CFG.CACHE_DIR):
    """Read the cached scene table and rebuild the bounds tuple used by the splits."""
    df = pd.read_csv(Path(cache_dir) / "scenes_preprocessed.csv")
    df["bounds_ll"] = [None if np.isnan(l) else (l, b, r, t)
                       for l, b, r, t in zip(df.bounds_l, df.bounds_b, df.bounds_r, df.bounds_t)]
    return df


def prepare_dataset(force=False):
    """One call used by every experiment notebook.

    Extracts the archive and builds the .npy cache if it is missing, then returns
    (scene_df, meta) where meta holds the mask semantics and band names.
    """
    cache_dir = Path(CFG.CACHE_DIR)
    meta_path = cache_dir / "meta.json"
    if meta_path.exists() and (cache_dir / "scenes_preprocessed.csv").exists() and not force:
        meta = json.load(open(meta_path))
        print(f"Using cached data in {cache_dir}")
        return load_scene_table(cache_dir), meta
    root = extract_archive()
    pairs_df = discover_pairs(root)
    scan_df = scan_pairs(pairs_df)
    sem, _ = resolve_mask_semantics(scan_df)
    sel_idx, names = band_names(scan_df)
    build_cache(scan_df, sem, sel_idx, cache_dir)
    meta = dict(sem=sem, sel_idx=sel_idx, band_names=names, extract_dir=str(root))
    json.dump(meta, open(meta_path, "w"), indent=1, default=float)
    return load_scene_table(cache_dir), meta
