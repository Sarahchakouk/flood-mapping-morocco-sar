# Water Mapping in Sentinel-1 SAR Images of Morocco, Including the 2026 Floods

**U-Net, DeepLabV3+ and a CLIP Vision Transformer compared**

Aya Ismaili, Sarah Chakouk, School of Science and Engineering, Al Akhawayn University in Ifrane

Binary water segmentation of Sentinel-1 VV/VH images from five Moroccan zones (1,503 image/mask pairs),
including the January–February 2026 Loukkos and Sebou floods. Three models share one training recipe on a
single T4 GPU: U-Net from scratch (7.8 M), DeepLabV3+ with an ImageNet ResNet-34 (22.4 M) and a CLIP ViT-B/16
segmenter (88.4 M).

| Result | U-Net | DeepLabV3+ | CLIP-ViT |
|---|---:|---:|---:|
| Exp. A, test IoU (held-in) | 0.864 | 0.837 | **0.873** |
| Exp. B, mean IoU on unseen zone (Z1, Z2) | 0.851 | 0.834 | **0.855** |
| Flood-only IoU, Ksar El Kebir scene | 0.745 | 0.659 | **0.775** |
| Inference (ms / patch, T4) | 2.3 | **1.3** | 3.9 |

The tuned VV threshold baseline reaches 0.716 IoU. Paper: [documentation/paper/FinalProjectCNN.pdf](documentation/paper/FinalProjectCNN.pdf).

---

## Experiment map

Prefixes follow the order of the experiments in the paper (Section IV). `exp00` prepares the data used by all of them.

| ID | Experiment (paper section, tables/figures) | Data | Prompts | Notebook | Results |
|---|---|---|---|---|---|
| exp00 | Data preparation and exploration (III-A/B, Table II) | `data/raw` → `data/processed` | none (no LLM) | [exp00_data_preparation.ipynb](notebooks/exp00_data_preparation.ipynb) | [results/exp00_data_preparation/](results/exp00_data_preparation/) |
| exp01 | Experiment A: held-in test split (IV-A, Tables IV–V, Fig. 2) | all 5 zones, 70/15/15 horizontal bands | none (no LLM) | [exp01_heldin_split.ipynb](notebooks/exp01_heldin_split.ipynb) | [results/exp01_heldin_split/](results/exp01_heldin_split/) |
| exp02 | Experiment B: leave-one-zone-out (IV-B, Table VI) | train on 4 zones, test on Z1 or Z2 | none (no LLM) | [exp02_leave_one_zone_out.ipynb](notebooks/exp02_leave_one_zone_out.ipynb) | [results/exp02_leave_one_zone_out/](results/exp02_leave_one_zone_out/) |
| exp03 | Computational cost (IV-C, Table VII) | runs of exp01 + exp02 | none (no LLM) | [exp03_computational_cost.ipynb](notebooks/exp03_computational_cost.ipynb) | [results/exp03_computational_cost/](results/exp03_computational_cost/) |
| exp04 | Floodwater vs. permanent water case study (III-F, IV-D, Table VIII) | scene `Z1_000` + JRC occurrence layer (`auxiliary/`) | none (no LLM) | [exp04_flood_vs_permanent_water.ipynb](notebooks/exp04_flood_vs_permanent_water.ipynb) | [results/exp04_flood_vs_permanent_water/](results/exp04_flood_vs_permanent_water/) |
| exp05 | Thresholding baselines, bootstrap CIs, error analysis (IV-E, Table IX) | Exp. A train (fit) / test (score) | none (no LLM) | [exp05_threshold_baselines.ipynb](notebooks/exp05_threshold_baselines.ipynb) | [results/exp05_threshold_baselines/](results/exp05_threshold_baselines/) |

Every results folder has the same three subfolders: `tables/` (paper tables and summaries), `logs/`
(splits, per-model results, per-image metrics, training histories) and `figures/`.

| ID | `tables/` | `logs/` | `figures/` |
|---|---|---|---|
| exp00 | `table2_dataset_summary_per_zone.csv`, `band_separability_auc.csv`, `mask_pixel_counts.csv`, `dataset_facts.csv` | `scenes_preprocessed.csv` (on re-run) | `eda_examples`, `eda_pixel_distributions`, `eda_class_imbalance`, `eda_dimensions` |
| exp01 | `table4_test_metrics.csv`, `table5_per_zone_metrics.csv` | `split_A_summary.csv`, `normalisation_train_stats.csv` | `fig2_side_by_side`, `confusion_matrices`, `augmentation_check`, `<model>_predictions` |
| exp02 | `table6_iou_heldout_zone.csv`, `table6_per_fold_metrics.csv` | `split_B_summary.csv`, `B_Z1_clip_vit_training_history.csv` | `B_Z1_clip_vit_training_curves`, `B_Z2_unet_predictions` |
| exp03 | `table7_model_cost.csv` | `cost_mean_over_A_and_B_Z2.csv` | `comparison_cost`, `comparison_metrics_A_and_B_Z2`, `comparison_per_zone` |
| exp04 | `table8_flood_vs_permanent_iou.csv`, `flood_vs_permanent_scores.csv`, `scene_Z1_000_facts.csv` | – | `flood_vs_permanent_B_Z1` (+ `supplementary/` with Exp. A checkpoints) |
| exp05 | `table9_baselines_bootstrap_ci.csv`, `paired_differences.csv`, `error_share_pct.csv`, `error_pixels_by_type_millions.csv`, `per_zone_iou_with_baselines.csv`, `vv_thresholds.csv` | `patch_level_counts.csv` (on re-run) | `baseline_ci`, `error_analysis_worst_patches` |

## Notebook layout

All notebooks have the same order, so they read the same way:

1. **Header**: purpose, paper section, inputs, outputs, which notebook to run first, runtime, contents
2. **Setup**: 1.1 install packages · 1.2 get the code and set paths · 1.3 imports and configuration
3. **Load the data** from the exp00 cache
4. **Experiment steps** in execution order: split → train or load models → results (paper tables) → figures
5. **Save and summary**: lists the files written and shows the values reported in the paper, so a re-run can be checked against them

## Repository structure

```
flood-mapping-morocco-sar/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md              # dataset source (Zenodo, CC BY 4.0), layout, cache format
│   ├── raw/                   # downloaded archive (git-ignored)
│   ├── processed/             # .npy cache from exp00 (git-ignored)
│   └── scripts/download_data.py
├── prompts/
│   └── README.md              # no LLM prompts are used (explained there)
├── notebooks/
│   ├── exp00_data_preparation.ipynb
│   ├── exp01_heldin_split.ipynb
│   ├── exp02_leave_one_zone_out.ipynb
│   ├── exp03_computational_cost.ipynb
│   ├── exp04_flood_vs_permanent_water.ipynb
│   ├── exp05_threshold_baselines.ipynb
│   └── original/flood_mapping_morocco_sar_FINAL.ipynb   # the executed all-in-one notebook behind the paper
├── src/floodseg/
│   ├── config.py      # hyperparameters (Table III), paths, seed, device
│   ├── data.py        # extraction, image/mask pairing, checks, dB conversion, .npy cache
│   ├── splits.py      # leakage-aware splits (Exp. A bands, Exp. B leave-one-zone-out)
│   ├── dataset.py     # normalisation, augmentation, patch dataset, weighted sampler
│   ├── models.py      # U-Net, DeepLabV3+, CLIP-ViT segmenter
│   ├── metrics.py     # IoU, Dice, precision, recall
│   ├── train.py       # BCE + Dice loss, training loop with resume, run_setting()
│   ├── evaluate.py    # inference, tables, VV baselines, bootstrap, error categories, JRC mask
│   └── viz.py         # SAR rendering, overlays, error maps
├── results/
│   └── expXX_<name>/
│       ├── tables/    # paper tables (table2 … table9) and summaries
│       ├── logs/      # splits, per-model results, training histories
│       └── figures/   # png figures
└── documentation/
    ├── paper/         # FinalProjectCNN.docx (source), FinalProjectCNN.pdf (compiled), figures/
    └── presentation/  # slides
```

## How to reproduce

1. Get the data (see [data/README.md](data/README.md)) and put `SAR_Morocco.zip` in Google Drive (`MyDrive/`).
2. Open a notebook in Colab with a **T4 GPU**, set `REPO_URL` in the first cell, and run all.
   Order: `exp00` → `exp01` → `exp02` → `exp03` → `exp04` → `exp05`.
   - exp01 and exp02 train the models; checkpoints are written to `MyDrive/SAR_morocco_results/runs/<exp>/<model>/`
     and a run resumes from `last.pt` after a disconnect. A finished run is loaded, not retrained.
   - exp03–exp05 only evaluate the saved checkpoints.
3. Each notebook writes to `results/<expXX_name>/tables`, `logs` and `figures`.

Local run: `pip install -r requirements.txt`, then set `SAR_ZIP`, `SAR_CACHE`, `SAR_RUNS` and start Jupyter in `notebooks/`.

Training setup (all models): AdamW, lr 3e-4 (pretrained encoders ×0.1), weight decay 1e-4, batch 16, fp16,
≤ 40 epochs, LR ×0.5 after 3 epochs without validation-IoU gain, early stop after 10, loss = weighted BCE
(w+ = min(5, (1−p)/p)) + soft Dice, threshold 0.5, seed 42.

## Notes on the results

- The numbers in `results/` were exported from the executed notebook
  [`notebooks/original/flood_mapping_morocco_sar_FINAL.ipynb`](notebooks/original/flood_mapping_morocco_sar_FINAL.ipynb),
  which is the run behind the paper. The `expXX` notebooks are the same code split by experiment and reorganised
  into `src/`; re-running them regenerates these tables and figures (column layout can differ slightly).
  The split notebooks have not been re-executed end to end yet.
- Exp. B was completed for two of the five held-out zones (Z1, Z2) because of Colab GPU limits. For the Z1 fold,
  CLIP was trained with batch size 8. Only test IoU was logged for U-Net and DeepLabV3+ on Z1, so the other
  metrics of those two rows are blank in `table6_per_fold_metrics.csv`.
- Table VII in the paper averages all runs; `cost_mean_over_A_and_B_Z2.csv` is the intermediate average over the
  A and B_Z2 runs printed in the original notebook.
- **Open issue:** re-evaluating the CLIP checkpoint in exp05 gives pooled IoU 0.739 instead of the 0.873 of
  Table IV. The paper leaves CLIP out of the intervals, differences and error shares until this is resolved.
- Each model was trained once with one seed, so small differences (0.004–0.009 IoU between CLIP and U-Net) may be
  seed noise. The reference masks were made by thresholding, so the models map water, not floods specifically.

## Data and licence

SAR Morocco Flood Dataset: M. Kzadri et al., Zenodo, 2026, doi:10.5281/zenodo.22964153 (CC BY 4.0).
JRC Global Surface Water: Pekel et al., *Nature* 540, 2016.
