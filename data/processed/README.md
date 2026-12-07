# data/processed

This folder is empty on GitHub on purpose. The processed files are made by
`notebooks/exp00_data_preparation.ipynb` from the raw images: one set of `.npy` files per image
(about 1,500 images), which is too big to put in git.

If you run the notebooks locally and set `SAR_CACHE=data/processed`, the files will be saved here.
On Colab they are saved in `/content/sar_cache` instead.

What each file contains is explained in [../README.md](../README.md).
