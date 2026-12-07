# Settings shared by all the notebooks. The values are the ones we used for the paper.
# Paths default to Colab + Google Drive and can be changed with environment variables.
import os
import random
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


class CFG:
    # paths
    ZIP_PATH = os.environ.get("SAR_ZIP", "/content/drive/MyDrive/SAR_Morocco.zip")
    EXTRACT_DIR = os.environ.get("SAR_EXTRACT", "/content/SAR_morocco")
    CACHE_DIR = os.environ.get("SAR_CACHE", "/content/sar_cache")  # preprocessed .npy files
    RUNS_DIR = os.environ.get("SAR_RUNS", "/content/drive/MyDrive/SAR_morocco_results/runs")  # checkpoints, kept on Drive
    RESULTS_DIR = os.environ.get("SAR_RESULTS", str(REPO_ROOT / "results"))  # tables and figures

    SEED = 42
    USE_AMP = True
    NUM_WORKERS = 2
    BATCH_SIZE = 16  # we had to use 8 for CLIP on the Z1 fold

    # input data (None = work it out from the files)
    BANDS = None
    INPUT_UNIT = "auto"  # "auto" | "dB" | "linear" | "raw"
    DB_VALID_RANGE = (-70.0, 40.0)  # values outside this are treated as invalid
    ADD_VV_VH_DIFF_CHANNEL = False
    FLOOD_VALUES = None
    PERM_WATER_VALUES = None
    BG_VALUES = None
    IGNORE_VALUES = None
    PERM_WATER_POLICY = "negative"

    # patches
    PATCH_SIZE = 224  # multiple of 16; 224 = native CLIP ViT-B/16 resolution
    TRAIN_STRIDE = 160  # training patches overlap
    MIN_VALID_FRAC = 0.5  # skip training patches that are mostly invalid
    POS_OVERSAMPLE = 2.0  # patches with at least 1% water are drawn 3 times as often
    MAX_TRAIN_PATCHES_PER_EPOCH = None
    NORM_CLIP_PERCENTILES = (1, 99)  # per-channel clipping, fitted on training pixels only

    # splits
    VAL_FRAC = 0.15
    TEST_FRAC = 0.15
    OVERLAP_GROUPING = True  # scenes whose footprints overlap are kept in the same split
    OVERLAP_THRESH = 0.02
    HOLDOUT_ZONES = ["Zone 1 - Ksar El Kebir", "Zone 2 - Al Wahda"]  # the two folds we ran for the paper

    # models
    MODELS = ["unet", "deeplabv3plus", "clip_vit"]
    UNET_BASE = 32
    DEEPLAB_ENCODER = "resnet34"
    DEEPLAB_WEIGHTS = "imagenet"
    CLIP_NAME = "openai/clip-vit-base-patch16"
    CLIP_PRETRAINED = True
    CLIP_LAYERS = (4, 8, 12)  # transformer blocks whose outputs go to the decoder
    CLIP_DECODER_CH = 256
    ENCODER_LR_MULT = 0.1  # pretrained encoders get a 10x smaller learning rate

    # training
    EPOCHS = 40
    LR = 3e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    EARLY_STOP_PATIENCE = 10
    LR_PATIENCE = 3
    LR_FACTOR = 0.5
    POS_WEIGHT = "auto"  # "auto" (from train pixel ratio, clipped to [1, POS_WEIGHT_MAX]) or a float or None
    POS_WEIGHT_MAX = 5.0
    BCE_W, DICE_W = 1.0, 1.0
    SAVE_LAST_EVERY = 2
    FORCE_RETRAIN = False  # False = load a finished run instead of training again

    # evaluation
    THRESHOLD = 0.5
    TUNE_THRESHOLD_ON_VAL = False  # if True, pick the threshold maximising validation IoU (never uses test data)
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
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} | {p.total_memory / 1e9:.1f} GB | compute capability {p.major}.{p.minor}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        print("warning: no GPU detected, training will be extremely slow. Runtime > Change runtime type > GPU.")
    print("Mixed precision:", USE_AMP)
    return DEVICE


def exp_results_dir(name):
    # results/<name>/ with tables/, logs/ and figures/
    d = Path(CFG.RESULTS_DIR) / name
    for sub in ("tables", "logs", "figures"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d
