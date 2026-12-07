# Data

The images are not in this repository because there are about 3,000 GeoTIFFs. We used the public
SAR Morocco Flood Dataset (Kzadri et al., Zenodo, 2026, doi:[10.5281/zenodo.22964153](https://doi.org/10.5281/zenodo.22964153)),
which is under CC BY 4.0.

## Getting the data

With the script:

```bash
python data/scripts/download_data.py --out data/raw
```

This downloads the files of the Zenodo record into `data/raw/`. If the record is one zip file, set `SAR_ZIP`
to it. If not, zip the extracted `zenodo/` folder and name it `SAR_Morocco.zip`.

By hand: download the archive from the Zenodo page and put it in Google Drive as `MyDrive/SAR_Morocco.zip`.
That is the path the notebooks use on Colab (`CFG.ZIP_PATH`).

You can change the paths with these environment variables: `SAR_ZIP`, `SAR_EXTRACT`, `SAR_CACHE`, `SAR_RUNS`,
`SAR_RESULTS`.

## Folders

```
data/
├── raw/          # the Zenodo archive or the extracted GeoTIFFs (not in git)
├── processed/    # .npy files made by notebooks/exp00_data_preparation.ipynb (not in git)
└── scripts/      # download script
```

### raw/ after extracting

```
zenodo/
├── Zone1_KsarElKebir/        raw/ (full scene and WaterMask), patches/images, patches/masks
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

In total there are 1,503 image/mask pairs: 1,497 patches of 256x256 and 6 full scenes. Each image has 2 bands
(VV and VH) in dB, in EPSG:4326, with a pixel size of 9e-5 degrees (about 10 m). In the masks 0 is background
and 1 is water. The mask is all the water on the date of the image, not only flood water.

### processed/ (made by exp00)

For each pair, for example `Z1_000`:

| File | What it has |
|---|---|
| `<scene_id>_img.npy` | float32 (2, H, W) in dB, bad pixels replaced by the band median |
| `<scene_id>_lab.npy` | uint8 (H, W): 0 background, 1 water, 255 ignored |
| `<scene_id>_valid.npy` | bool (H, W): True where the value is finite and between -70 and 40 dB |
| `scenes_preprocessed.csv` | one row per scene: zone, size, water fraction, bounds, file paths |
| `meta.json` | what the mask values mean and the band names |

On Colab these files go to `/content/sar_cache` (`CFG.CACHE_DIR`). The normalisation values are computed on
the training scenes of each experiment and saved with the checkpoints in `runs/<exp>/norm.json`.
