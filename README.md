# Resolution-Shortcuts

Reference implementation for:

**When medical image classifiers learn resolution instead of disease: a shortcut-injection test of whether fixes work**

## Contents

- `resolution_shortcut.py`: the methods described in the paper: the resolution operator D_r, the pixel-level
  shortcut audit (Laplacian variance, the high-frequency share rho_HF, the metadata and sharpness-only flag rule),
  the perceptual hash over eight rotations and reflections, duplicate and patient grouping and grouped folds,
  the shortcut injection and the chain test, the generic fixes (resolution augmentation, SRC, ADV, AugMix, blur,
  JPEG), Canon, FP-canon, RDC and RDC-fp, Route-aug, the anti-aliased ConvNeXt-T, Photo-aug (colour jitter,
  greyscale and blur), the two ablations (Canon-24 and FP-canon without its pre-filter), the graded injection and
  the equal-shrinking control, the training recipe, the recall, macro-F1, calibration-error and shrink-test
  measures, the statistical tests, the pre-specified decision rules, the exploratory threshold checks, the
  exposed-image contrast, the scoring of trained models on external photographs and the spectral analysis.
- `demo.py`: runs the audit, the grouped folds, the injection test with plain inputs and with the FP-canon view,
  a partial injection and the equal-shrinking control with plain inputs,
  a one-epoch training and prediction pass of every configuration in `CONFIGS` on an injected fold, the spectral
  analysis, the statistics, the exploratory checks and the decision rules on synthetic stripe textures with an injected resolution
  shortcut, then checks the implementation against independent references. Needs none of the datasets, downloads
  no weights, and finishes in about three minutes on a CPU. The toy numbers illustrate the mechanism
  and are not evidence for the paper's results; at this scale the decision rules print FAIL.

```
pip install -r requirements.txt
python demo.py
```

The models of the paper are built with `resolution_shortcut.build_model`; pass `pretrained=True` for the
ImageNet-1k weights listed in `resolution_shortcut.BACKBONES`.

Tested with torch 2.16, timm 1.0.32, numpy 2.6, scipy 1.18, scikit-learn 1.10.

## Datasets

The three training datasets are public: the external-eye dataset of Bitto et al. (2024) on Mendeley Data
(doi:10.17632/n9zp473wfw.1); version 1 of the Monkeypox Skin Lesion Dataset (MSLD; Ali et al., 2022) on Kaggle
(kaggle.com/datasets/nafin59/monkeypox-skin-lesion-dataset); and PAD-UFES-20 (Pacheco et al., 2020, Data in
Brief), used from its Kaggle copy (kaggle.com/datasets/mahdavi1202/skin-cancer).

The external photographs of healthy and cataract eyes come from the Kaggle collection
kaggle.com/datasets/nandanp6/cataract-image-dataset, whose images are marked as copyright of their authors; none is
part of this repository.

The feature-similarity links of the eye dataset use features from a ConvNeXt-T fine-tuned on that dataset;
those weights are not part of this release.
