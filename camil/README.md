# CAMIL

PyTorch CAMIL training/evaluation for the repository's existing feature tensors and coordinate CSVs. Spatial heatmaps are deferred.

## Run

Use the CLAM environment, or install `python -m pip install -r camil/requirements.txt`. Edit [config.yaml](config.yaml), then run from the repository root:

```bash
python -m camil.train --config camil/config.yaml
python -m camil.evaluate --config camil/config.yaml
# Select an older run explicitly:
python -m camil.evaluate --config camil/config.yaml --checkpoint /path/to/best_model.pth
python -m camil.test_integration
pytest -q tests/test_camil.py camil/test_integration.py
```

Direct `python camil/train.py` and `python camil/evaluate.py` execution also works. Relative paths resolve against the configuration file. Partial configurations inherit the annotated defaults.

Input layout is `data_root/class/slide/tissue_features_<model>.pt` plus aligned `tissue_tiles.csv` containing `x,y`. Tensor files can also contain a `features` mapping entry.

## Reproducibility and outputs

The dataset subclasses CLAM's dataset. Identical data, feature suffix, class order, split ratios, seed, bag level, normalization, tile cap, sampling method and epoch yield identical CLAM/LR bags and tile indices. Graph construction consumes no random numbers. Matching seeds alone does not equalize different sampling settings or model training trajectories.

Runs live in `output_dir/camil/<timestamp>/`: best/final checkpoints, frozen configuration, split manifest, history JSON/PNG, and best-model validation confusion matrices. Standalone evaluation adds validation/test reports, confusion matrices and prediction CSV/JSON at the checkpoint bag level and optional supplementary level. Evaluation freezes model/data settings and checks split membership; it does not fingerprint feature contents. Undefined AUC is saved as null.

## Reference fidelity

Based on [ICLR_CAMIL](https://github.com/olgarithmics/ICLR_CAMIL/tree/5f8ef577e040293794d0f695ceb810f890c5e9f7) and [Fourkioti et al., ICLR 2024](https://openreview.net/forum?id=rzBskAEmoc).

- Preserves fixed-landmark Nyström attention, left padding, iterative inverse, and the released TensorFlow channels-last residual convolution, including its unusual head-axis layout.
- Follows released code where the paper differs: normalized cosine graph weights; self plus seven neighbors; raw-feature value projection; squared negative-sigmoid fusion with factors of two.
- Adds a linear projection for non-512 feature widths. Binary classification uses one sigmoid-equivalent logit; multiclass uses softmax.
- Builds sparse graphs after sampling. Default tissue isolation prevents links between separate crop coordinate frames; slide scope requires common WSI coordinates. Small bags and distance ties are handled deterministically.
- Keeps upstream optimizer/loss defaults; batching, tile caps, class weighting and generalized loss are configurable extensions. Weighted-mean class weights cancel for a single-bag update; increase accumulation when enabling them.

This is a source-guided port with numerical regression tests, not bitwise TensorFlow/checkpoint compatibility or a reproduction of published clinical performance.
