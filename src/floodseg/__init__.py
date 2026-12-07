"""floodseg: water segmentation in Sentinel-1 SAR images of Morocco (U-Net, DeepLabV3+, CLIP-ViT).

Modules
-------
config    shared hyperparameters and paths (CFG), device, seeding
data      archive extraction, image/mask pairing, preprocessing and .npy cache
splits    leakage-aware splits for Experiment A (bands) and B (leave-one-zone-out)
dataset   normalisation, augmentation, patch dataset, data loaders
models    U-Net, DeepLabV3+ and the CLIP-ViT segmenter
metrics   IoU / Dice / precision / recall
train     loss, training loop with checkpoint resume, run_setting()
evaluate  inference, result tables, thresholding baselines, bootstrap, error analysis
viz       plotting helpers
"""
from .config import CFG, DEVICE, MODEL_COLORS, MODEL_LABELS, USE_AMP, exp_results_dir, set_seed, setup_device

__all__ = ["CFG", "DEVICE", "USE_AMP", "MODEL_LABELS", "MODEL_COLORS", "set_seed", "setup_device", "exp_results_dir"]
