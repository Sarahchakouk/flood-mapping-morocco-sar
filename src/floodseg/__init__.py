# Code from our project notebook, split into modules so each experiment notebook can import it.
#   config    settings, paths, seed, device
#   data      unzip, pair images with masks, preprocess, cache as .npy
#   splits    train/val/test splits for experiments A and B
#   dataset   normalisation, augmentation, patches, data loaders
#   models    U-Net, DeepLabV3+, CLIP-ViT segmenter
#   metrics   IoU, Dice, precision, recall
#   train     loss and training loop
#   evaluate  prediction, tables, threshold baselines, bootstrap, error types
#   viz       plots
from .config import CFG, DEVICE, MODEL_COLORS, MODEL_LABELS, USE_AMP, exp_results_dir, set_seed, setup_device

__all__ = ["CFG", "DEVICE", "USE_AMP", "MODEL_LABELS", "MODEL_COLORS", "set_seed", "setup_device", "exp_results_dir"]
