# Prompts

**No experiment in this project uses a language model.** All five experiments are supervised image
segmentation (U-Net, DeepLabV3+, CLIP-ViT) or thresholding; there is no prompting, LLM-as-judge or
text generation in the pipeline, so there are no prompt templates to report per experiment.

| Experiment | Prompt template |
|---|---|
| exp01_heldin_split | none (no LLM) |
| exp02_leave_one_zone_out | none (no LLM) |
| exp03_computational_cost | none (no LLM) |
| exp04_flood_vs_permanent_water | none (no LLM) |
| exp05_threshold_baselines | none (no LLM) |

The CLIP ViT-B/16 encoder in exp01/exp02 is used only as a pretrained **image** encoder: its text
tower is discarded and no text prompts are used.

As stated in the paper's "Acknowledgment of Generative AI Use", Claude (Anthropic) was used to help edit and
shorten the paper text and format it to the IEEE template. This was writing assistance only and did not
produce any data, labels or results.
