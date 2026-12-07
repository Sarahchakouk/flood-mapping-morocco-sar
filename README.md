# Water Mapping in Sentinel-1 SAR Images of Morocco, Including the 2026 Floods

Aya Ismaili and Sarah Chakouk, School of Science and Engineering, Al Akhawayn University in Ifrane

This is the code for our final project. We trained three models to find water in Sentinel-1 radar images
(VV and VH bands) from five zones in Morocco, 1,503 image/mask pairs in total. Two of the zones include the
January-February 2026 floods (Loukkos and Sebou). The models are a U-Net trained from scratch (7.8M parameters),
DeepLabV3+ with an ImageNet ResNet-34 encoder (22.4M) and a segmenter built on the CLIP ViT-B/16 image encoder
(88.4M). All three use the same training settings and were trained on one T4 GPU in Colab.

Main numbers from the paper:

| | U-Net | DeepLabV3+ | CLIP-ViT |
|---|---:|---:|---:|
| Exp. A, test IoU | 0.864 | 0.837 | 0.873 |
| Exp. B, mean IoU on the left-out zone (Z1, Z2) | 0.851 | 0.834 | 0.855 |
| Flood-only IoU on the Ksar El Kebir scene | 0.745 | 0.659 | 0.775 |
| Inference time (ms per patch, T4) | 2.3 | 1.3 | 3.9 |

For comparison, a single threshold on VV gets 0.716 IoU.

The paper is in [documentation/paper/FinalProjectCNN.pdf](documentation/paper/FinalProjectCNN.pdf) and the
slides are in [documentation/presentation/FinalPresentation_Aya_Sarah.pdf](documentation/presentation/FinalPresentation_Aya_Sarah.pdf).

## Experiments

The notebooks are numbered in the order the experiments appear in the paper (Section IV). exp00 only prepares
the data, and the others use what it saves.

| ID | Experiment (paper section, tables) | Data | Notebook | Results |
|---|---|---|---|---|
| exp00 | Data preparation and exploration (III-A, III-B, Table II) | `data/raw`, saved to `data/processed` | [exp00_data_preparation.ipynb](notebooks/exp00_data_preparation.ipynb) | [results/exp00_data_preparation/](results/exp00_data_preparation/) |
| exp01 | Experiment A, test split inside the same zones (IV-A, Tables IV and V, Fig. 2) | all 5 zones, split 70/15/15 in horizontal bands | [exp01_heldin_split.ipynb](notebooks/exp01_heldin_split.ipynb) | [results/exp01_heldin_split/](results/exp01_heldin_split/) |
| exp02 | Experiment B, leave one zone out (IV-B, Table VI) | train on 4 zones, test on Z1 or Z2 | [exp02_leave_one_zone_out.ipynb](notebooks/exp02_leave_one_zone_out.ipynb) | [results/exp02_leave_one_zone_out/](results/exp02_leave_one_zone_out/) |
| exp03 | Computational cost (IV-C, Table VII) | the trained models from exp01 and exp02 | [exp03_computational_cost.ipynb](notebooks/exp03_computational_cost.ipynb) | [results/exp03_computational_cost/](results/exp03_computational_cost/) |
| exp04 | Floodwater versus permanent water (III-F, IV-D, Table VIII) | scene `Z1_000` and the JRC water occurrence layer in `auxiliary/` | [exp04_flood_vs_permanent_water.ipynb](notebooks/exp04_flood_vs_permanent_water.ipynb) | [results/exp04_flood_vs_permanent_water/](results/exp04_flood_vs_permanent_water/) |
| exp05 | Threshold baselines, bootstrap intervals and error analysis (IV-E, Table IX) | thresholds fitted on Exp. A train, scored on Exp. A test | [exp05_threshold_baselines.ipynb](notebooks/exp05_threshold_baselines.ipynb) | [results/exp05_threshold_baselines/](results/exp05_threshold_baselines/) |

Each results folder has three subfolders: `tables/` for the paper tables, `logs/` for splits, per-model results
and training histories, and `figures/` for the plots.

| ID | `tables/` | `logs/` | `figures/` |
|---|---|---|---|
| exp00 | `table2_dataset_summary_per_zone.csv`, `band_separability_auc.csv`, `mask_pixel_counts.csv`, `dataset_facts.csv` | `scenes_preprocessed.csv` (written when the notebook is run) | `eda_examples`, `eda_pixel_distributions`, `eda_class_imbalance`, `eda_dimensions` |
| exp01 | `table4_test_metrics.csv`, `table5_per_zone_metrics.csv` | `split_A_summary.csv`, `normalisation_train_stats.csv` | `fig2_side_by_side`, `confusion_matrices`, `augmentation_check`, `<model>_predictions` |
| exp02 | `table6_iou_heldout_zone.csv`, `table6_per_fold_metrics.csv` | `split_B_summary.csv`, `B_Z1_clip_vit_training_history.csv` | `B_Z1_clip_vit_training_curves`, `B_Z2_unet_predictions` |
| exp03 | `table7_model_cost.csv` | `cost_mean_over_A_and_B_Z2.csv` | `comparison_cost`, `comparison_metrics_A_and_B_Z2`, `comparison_per_zone` |
| exp04 | `table8_flood_vs_permanent_iou.csv`, `flood_vs_permanent_scores.csv`, `scene_Z1_000_facts.csv` | none | `flood_vs_permanent_B_Z1` |
| exp05 | `table9_baselines_bootstrap_ci.csv`, `paired_differences.csv`, `error_share_pct.csv`, `error_pixels_by_type_millions.csv`, `per_zone_iou_with_baselines.csv`, `vv_thresholds.csv` | `patch_level_counts.csv` (written when the notebook is run) | `baseline_ci`, `error_analysis_worst_patches` |

## How the notebooks are organised

Every notebook starts with a short note on what it does, which part of the paper it belongs to, what it
needs and which notebook to run before it. Then:

1. Setup: install packages, get the code and set the paths, imports
2. Data loading, from the cache made by exp00
3. The steps of the experiment, in the order we ran them (split, training, evaluation, prediction plots)
4. Saved files: what was written to `results/`, and the numbers from our run so you can compare

## Folders

```
flood-mapping-morocco-sar/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md              # where the data comes from and how it is stored
│   ├── raw/                   # the downloaded archive (not in git)
│   ├── processed/             # .npy files made by exp00 (not in git)
│   └── scripts/download_data.py
├── notebooks/
│   ├── exp00_data_preparation.ipynb
│   ├── exp01_heldin_split.ipynb
│   ├── exp02_leave_one_zone_out.ipynb
│   ├── exp03_computational_cost.ipynb
│   ├── exp04_flood_vs_permanent_water.ipynb
│   ├── exp05_threshold_baselines.ipynb
│   └── original/Notebook_FINAL_11.ipynb   # our original notebook, with the outputs used in the paper
├── src/floodseg/
│   ├── config.py      # settings (Table III), paths, seed
│   ├── data.py        # unzip, match images to masks, convert to dB, save .npy
│   ├── splits.py      # Exp. A band split and Exp. B leave-one-zone-out
│   ├── dataset.py     # normalisation, augmentation, patches
│   ├── models.py      # U-Net, DeepLabV3+, CLIP-ViT segmenter
│   ├── metrics.py     # IoU, Dice, precision, recall
│   ├── train.py       # loss and training loop
│   ├── evaluate.py    # prediction, tables, VV thresholds, bootstrap, error types, JRC mask
│   └── viz.py         # plots
├── results/
│   └── expXX_<name>/
│       ├── tables/
│       ├── logs/
│       └── figures/
└── documentation/
    ├── paper/         # FinalProjectCNN.docx and .pdf, figures/
    └── presentation/  # FinalPresentation_Aya_Sarah.pptx and .pdf
```

## Running it

1. Download the data (see [data/README.md](data/README.md)) and put `SAR_Morocco.zip` in your Google Drive
   (`MyDrive/`).
2. Open a notebook in Colab with a T4 GPU and run all cells. Run them in order, exp00 first, then exp01 to exp05.
   - exp01 and exp02 train the models. Checkpoints are saved to `MyDrive/SAR_morocco_results/runs/<exp>/<model>/`.
     If Colab stops, run the cell again and it continues from `last.pt`. If a model already finished, it is loaded
     instead of trained again.
   - exp03, exp04 and exp05 only use the saved checkpoints.
3. Each notebook saves its outputs to `results/<expXX_name>/`.

To run locally: `pip install -r requirements.txt`, set `SAR_ZIP`, `SAR_CACHE` and `SAR_RUNS`, and open the
notebooks in Jupyter.

Training settings, the same for all models: AdamW, learning rate 3e-4 (0.1x that for pretrained encoders),
weight decay 1e-4, batch size 16, fp16, up to 40 epochs. The learning rate is halved after 3 epochs without
improvement in validation IoU, and training stops after 10. The loss is weighted BCE (positive weight
min(5, (1-p)/p)) plus soft Dice. Threshold 0.5, seed 42.

## Notes on the results

- The files in `results/` come from our original notebook,
  [notebooks/original/Notebook_FINAL_11.ipynb](notebooks/original/Notebook_FINAL_11.ipynb). That is the
  run the paper reports. The exp notebooks contain the same code, split by experiment, with the shared parts
  moved into `src/`. We have not run the split notebooks from start to end yet, so if you run them the tables
  may look a little different (column order, for example).
- In Exp. B we only finished two of the five zones (Z1 and Z2) because of the Colab GPU limits. For Z1, CLIP
  was trained with batch size 8. For U-Net and DeepLabV3+ on Z1 we only saved the test IoU, so the other
  columns are empty for those rows in `table6_per_fold_metrics.csv`.
- Table VII in the paper is the average over all runs. `cost_mean_over_A_and_B_Z2.csv` is the average over the
  A and B_Z2 runs only, as printed in the original notebook.
- When we evaluated the CLIP checkpoint again in exp05 we got a pooled IoU of 0.739, not the 0.873 in Table IV.
  We have not found why yet, so the paper does not use CLIP in the intervals, differences and error shares.
- Each model was trained once with one seed, so the small differences between CLIP and U-Net (0.004 to 0.009 IoU)
  could be due to the seed. The reference masks were made by thresholding and include all water, so the models
  learn to map water in general, not floods only.

## Data and licence

SAR Morocco Flood Dataset: M. Kzadri et al., Zenodo, 2026, doi:10.5281/zenodo.22964153 (CC BY 4.0).
JRC Global Surface Water: Pekel et al., Nature 540, 2016.
