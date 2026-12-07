# Data

The raw data is **not stored in this repository** (about 3,000 GeoTIFFs). It is the public
**SAR Morocco Flood Dataset** (Kzadri et al., Zenodo, 2026, doi:[10.5281/zenodo.22964153](https://doi.org/10.5281/zenodo.22964153)),
licensed CC BY 4.0.

## Get the data

Option A, script:

```bash
python data/scripts/download_data.py --out data/raw
```

This downloads the Zenodo record files into `data/raw/`. If the record ships a single zip, point
`SAR_ZIP` at it; otherwise zip the extracted `zenodo/` folder as `SAR_Morocco.zip`.

Option B, manual: download the archive from the Zenodo page and upload it to Google Drive as
`MyDrive/SAR_Morocco.zip` (the default `CFG.ZIP_PATH` used on Colab).

Paths can be changed with environment variables: `SAR_ZIP`, `SAR_EXTRACT`, `SAR_CACHE`, `SAR_RUNS`, `SAR_RESULTS`.

## Layout

```
data/
├── raw/          # Zenodo archive / extracted GeoTIFFs (git-ignored)
├── processed/    # .npy cache built by notebooks/exp00_data_preparation.ipynb (git-ignored)
└── scripts/      # download helper
```

### raw/ (as extracted)

```
zenodo/
├── Zone1_KsarElKebir/        raw/ (full scene + WaterMask), patches/images, patches/masks
├── Zone2_Sebou_AlWahda/
├── Zone3_SMBA_Bouregreg/
├── Zone4_Gharb/
├── Zone5_BinElOuidane/
└── auxiliary/                JRC_occurrence_Zone1_KsarElKebir.tif (used in exp04)
```

| Zone | Site | Pairs | Water (%) |
|---|---|---:|---:|
| Z1 | Ksar El Kebir, Loukkos basin (2026 flood) | 103 | 6.3 |
| Z2 | Al Wahda dam, Sebou | 294 | 16.6 |
| Z3 | Sidi Mohamed Ben Abdellah dam, Bouregreg | 177 | 7.6 |
| Z4 | Gharb plain, lower Sebou (2026 flood) | 888 | 13.0 |
| Z5 | Bin El Ouidane dam, Oum Er-Rbia | 41 | 25.0 |

1,503 image/mask pairs (1,497 patches of 256×256 + 6 full scenes), 2 bands (VV, VH) in dB, EPSG:4326,
9×10⁻⁵° pixels (about 10 m). Masks: 0 = background, 1 = water (`WaterMask`, all water on the acquisition date).

### processed/ (built by exp00)

For every pair `<scene_id>` (e.g. `Z1_000`):

| File | Content |
|---|---|
| `<scene_id>_img.npy` | float32 (2, H, W), dB, invalid pixels filled with the band median |
| `<scene_id>_lab.npy` | uint8 (H, W): 0 background, 1 water, 255 ignore |
| `<scene_id>_valid.npy` | bool (H, W): finite and within −70…40 dB |
| `scenes_preprocessed.csv` | one row per scene: zone, size, water fraction, footprint bounds, file paths |
| `meta.json` | mask semantics and band names |

On Colab the cache lives in `/content/sar_cache` (`CFG.CACHE_DIR`). Normalisation statistics are fitted
on the training split of each experiment and saved next to the checkpoints (`runs/<exp>/norm.json`).
