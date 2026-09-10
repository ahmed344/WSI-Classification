# CAMIL

PyTorch CAMIL training/evaluation for the repository's existing feature tensors and coordinate CSVs. Checkpoint-driven spatial attention heatmaps use the same tile coordinates and rendering helpers as CLAM/LR.

## Run

Use the CLAM environment, or install `python -m pip install -r camil/requirements.txt`. Edit [config.yaml](config.yaml), then run from the repository root:

```bash
python -m camil.train --config camil/config.yaml
python -m camil.evaluate --config camil/config.yaml
python -m camil.visualize_attention --config camil/config.yaml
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

## Spatial visualization

Edit the commented `visualization` section in [config.yaml](config.yaml). Set
`run_after_training: true` to render the best checkpoint after training (default:
`false`), or run the standalone command above against an existing checkpoint.
Display settings come from the launcher YAML, including for older checkpoints.
Model, feature, class, split, graph and bag-level settings remain checkpoint-driven.

Select samples from any combination of splits:

```yaml
visualization:
  splits: [train, val, test]
  samples:
    - "ClassName/SlideName"
    - "ClassName/OtherSlide/tissue_0"
  attention_source: both
```

Use exact class/slide folder names and tissue basenames without feature or image
suffixes. `samples: null` renders every bag in the selected splits; `[]` renders
none. Unknown IDs or IDs outside the selected splits raise errors. `max_bags`
limits bags per split after filtering. CLI equivalents are:

```bash
python -m camil.visualize_attention --config camil/config.yaml \
  --checkpoint /path/to/best_model.pth --splits train val test \
  --samples "ClassName/SlideName" "ClassName/OtherSlide/tissue_0"
```

For slide bags, inference retains all sampled tissues and the full graph even
when only one tissue is selected for display. Coordinates, scores and tile indices
are sliced together after inference. A tissue with no surviving sampled tiles is
recorded as skipped. Training bags use the checkpoint epoch's deterministic tile
selection. `use_all_tiles: true` removes caps and rebuilds graphs; this changes the
context and can change predictions.

Each tissue gets an original-thumbnail panel and shared MIL attention heatmap.
`attention_source: neighbor` shows neighbor attention, and `both` shows both.
The default MIL scores correspond to the reference model's `k_alpha` returned by
[upstream prediction](https://github.com/olgarithmics/ICLR_CAMIL/blob/5f8ef577e040293794d0f695ceb810f890c5e9f7/models/camil.py).
Neighbor `alpha` is a separate intermediate diagnostic. These attention scores are shared
across classes, not tile class probabilities or signed class evidence. No model
architecture or checkpoint schema changes are needed.

Outputs default to `<checkpoint-directory>/attention_heatmaps/<checkpoint-stem>/<split>/`:
PNG heatmaps, compressed NPZ files with raw MIL/neighbor weights, pre-softmax
neighbor scores, coordinates and original tile/tissue indices, and a JSON summary
with bag predictions and provenance. `paths.attention_output` or `--output-dir`
overrides the root. Names include identifier hashes to distinguish classes and
sanitized filenames. Display colors use CLAM's robust per-tissue limits; raw
weights retain their original bag normalization. Match `tile_size` to the CSV
coordinate units. Missing tissue images produce a labeled thumbnail placeholder.

## Class evidence heatmaps

Visualization writes one combined `*_attention.png` per tissue. The first row
contains the original thumbnail, selected attention maps, and an attribution map.
Attribution sums the absolute tile evidence across **all** classes, including
classes omitted by `evidence_classes`, with a separate magnitude colorbar.
The second row contains the selected signed class evidence panels with one shared
vertical red/blue colorbar. Red raises the chosen score and blue lowers it.
Class titles show probabilities in parentheses. A filled green title box marks a
correct prediction; a filled red box marks an incorrect prediction, with an
unfilled green box around the true class when displayed. Configure:

```yaml
visualization:
  attention_source: both  # Shared MIL attention and neighbor attention diagnostics.
  evidence: true
  evidence_classes: null  # All classes, or e.g. [ClassA, ClassB] in display order.
  evidence_target: centered_logit  # Alternative: logit.
```

CAMIL has a single shared MIL attention branch. Its neighbor-attention scores
are another shared diagnostic, not a second class-specific pooling branch.
Distinct learned attention branches per class would require changing and
retraining the model. Evidence panels instead use each class's existing linear
classifier weights and the attention-weighted, fused tile representations;
existing checkpoints work without retraining. Evidence always uses the final MIL
pooling weights, regardless of which attention diagnostic is displayed.

With `logit`, the tile evidence is `attention * (class_weight dot fused_tile)`.
Summing it across the bag and adding the separately reported classifier bias
reconstructs the original class logit. Bias is not assigned to spatial tiles.
The default `centered_logit` first subtracts the mean weight and bias across
**all** classes, including classes omitted from display. Contributions then
reconstruct `class_logit - mean(all_class_logits)`. This preserves the model's
softmax probabilities and measures each class relative to the mean class score.

Binary CAMIL represents logits as `[0, z]`: raw-logit evidence for class zero is
therefore zero. Centering gives `[-z/2, z/2]`, providing symmetric opposing maps
for both classes without inventing a second learned classifier.

NPZ exports add `class_evidence` shaped `[selected_classes, tissue_tiles]`,
`evidence_class_names`, `evidence_target`, `classifier_bias`, `bag_target_scores`,
`bag_evidence_sums`, `reconstruction_error`, and all-class `attribution` shaped
`[tissue_tiles]`. JSON reports the evidence diagnostics by class;
`heatmap_path`, `evidence_heatmap_path`, and `attribution_heatmap_path` point to
the same combined PNG. Scores retain full-bag normalization when displaying individual
tissues, and reconstruction is checked over the full bag before filtering.
Evidence arithmetic uses chunked float64 calculations to avoid TF32/autocast
rounding mismatches while preserving the original inference scores and global
precision settings. Set `evidence: false` to retain attention-only output.

These are additive contributions from **context-aware representations**. They
are neither tile class probabilities nor causal estimates of what removing a
tile would do: removing tiles also changes CAMIL's context and attention.
