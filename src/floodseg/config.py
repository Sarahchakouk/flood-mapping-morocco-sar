"""Shared configuration for every experiment (values match Section III of the paper).

Paths can be overridden with environment variables so the same code runs on Colab
(default paths below) or locally.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


class CFG:
    # ---- paths -------------------------------------------------------------
    ZIP_PATH = os.environ.get("SAR_ZIP", "/content/drive/MyDrive/SAR_Morocco.zip")
    EXTRACT_DIR = os.environ.get("SAR_EXTRACT", "/content/SAR_morocco")
    CACHE_DIR = os.environ.get("SAR_CACHE", "/content/sar_cache")          # data/processed equivalent
    RUNS_DIR = os.environ.get("SAR_RUNS", "/content/drive/MyDrive/SAR_morocco_results/runs")  # checkpoints (large)
    RESULTS_DIR = os.environ.get("SAR_RESULTS", str(REPO_ROOT / "results"))  # small csv/json/figures

    # ---- reproducibility / hardware ----------------------------------------
    SEED = 42
    USE_AMP = True
    NUM_WORKERS = 2
    BATCH_SIZE = 16

    # ---- input data ---------------------------------------------------------
    BANDS = None                 # None = all bands (VV, VH)
    INPUT_UNIT = "auto"          # "auto" | "dB" | "linear" | "raw"
    DB_VALID_RANGE = (-70.0, 40.0)
    ADD_VV_VH_DIFF_CHANNEL = False
    FLOOD_VALUES = None
    PERM_WATER_VALUES = None
    BG_VALUES = None
    IGNORE_VALUES = None
    PERM_WATER_POLICY = "negative"

    # ---- patches / sampling -------------------------------------------------
    PATCH_SIZE = 224             # native CLIP ViT-B/16 resolution
    TRAIN_STRIDE = 160
    MIN_VALID_FRAC = 0.5
    POS_OVERSAMPLE = 2.0         # patches with >=1% water drawn 3x as often
    MAX_TRAIN_PATCHES_PER_EPOCH = None
    NORM_CLIP_PERCENTILES = (1, 99)

    # ---- splits -------------------------------------------------------------
    VAL_FRAC = 0.15
    TEST_FRAC = 0.15
    OVERLAP_GROUPING = True
    OVERLAP_THRESH = 0.02
    HOLDOUT_ZONES = ["Zone 1 - Ksar El Kebir", "Zone 2 - Al Wahda"]   # the two folds reported in the paper

    # ---- models -------------------------------------------------------------
    MODELS = ["unet", "deeplabv3plus", "clip_vit"]
    UNET_BASE = 32
    DEEPLAB_ENCODER = "resnet34"
    DEEPLAB_WEIGHTS = "imagenet"
    CLIP_NAME = "openai/clip-vit-base-patch16"
    CLIP_PRETRAINED = True
    CLIP_LAYERS = (4, 8, 12)
    CLIP_DECODER_CH = 256
    ENCODER_LR_MULT = 0.1

    # ---- optimisation -------------------------------------------------------
    EPOCHS = 40
    LR = 3e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    EARLY_STOP_PATIENCE = 10
    LR_PATIENCE = 3
    LR_FACTOR = 0.5
    POS_WEIGHT = "auto"
    POS_WEIGHT_MAX = 5.0
    BCE_W, DICE_W = 1.0, 1.0
    SAVE_LAST_EVERY = 2
    FORCE_RETRAIN = False

    # ---- evaluation ---------------------------------------------------------
    THRESHOLD = 0.5
    TUNE_THRESHOLD_ON_VAL = False
    N_VIS_PER_ZONE = 2


MODEL_LABELS = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "clip_vit": "CLIP-ViT-B/16 seg."}
MODEL_COLORS = {"unet": "#4C78A8", "deeplabv3plus": "#F58518", "clip_vit": "#54A24B"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = CFG.USE_AMP and DEVICE.type == "cuda"


def set_seed(seed=CFG.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_device():
    """Print the hardware in use and enable TF32 on GPUs."""
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} | {p.total_memory / 1e9:.1f} GB | compute capability {p.major}.{p.minor}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: no GPU detected -> training will be extremely slow.")
    print("Mixed precision:", USE_AMP)
    return DEVICE


def exp_results_dir(name):
    """results/<expXX_name>/ with the same three subfolders for every experiment:
    tables/  paper tables and other summary csv
    logs/    per-model result json, per-image metrics, training histories, splits
    figures/ png figures
    """
    d = Path(CFG.RESULTS_DIR) / name
    for sub in ("tables", "logs", "figures"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d
