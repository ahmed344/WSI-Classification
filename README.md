# WSI-Classification

Clinical decision-support pipeline for **whole-slide image (WSI)** analysis of muscle biopsies, designed to help classify slides into clinically relevant categories (including **Myopathic** cases).

## Project Summary

This repository provides an end-to-end workflow for pathology WSIs:

- tissue segmentation and cropping from raw slides
- tile-level feature extraction using a histology foundation model
- weakly supervised classification with CLAM-MB
- model evaluation and attention heatmap visualization

Target classes currently used in this project:
`Healthy`, `Myopathic`, `Dystrophic`, `Inflammatory`, `Neurogenic`.

## End-to-End Workflow

```mermaid
flowchart TB
    rawSlides["RawWSI(.ndpi/.tiff)"] --> segmentation["TissueSegmentationAndCrop"]
    segmentation --> croppedOme["CroppedOME-TIFFTissues"]
    croppedOme --> featureExtraction["TileSamplingAndFeatureExtraction(H-optimus)"]
    featureExtraction --> featureBags["FeatureBags(.pt)+TileCoords(.csv)"]
    featureBags --> clamTraining["CLAM-MBTraining"]
    clamTraining --> checkpoint["ModelCheckpoint(best_model.pth)"]
    checkpoint --> evaluation["Evaluation(accuracy,CM,report)"]
    checkpoint --> attention["AttentionHeatmaps"]
```



## Key Capabilities

- **WSI preprocessing:** segment tissue regions and export pyramidal OME-TIFF crops.
- **Feature extraction** produces calibrated multiscale embeddings for H-Optimus, UNI2-h and GenBio.
- **MIL classification:** train CLAM-MB on variable-length tissue bags with attention and clustering regularization.
- **Evaluation outputs:** confusion matrix, classification report, and prediction artifacts.
- **Interpretability:** visualize class-branch and averaged attention maps over tissue regions.
- **Calibration** checks cropped OME pixel sizes against the original NDPI scan headers.

## Repository Structure

- `segmentation/` - Tissue detection, crop export and standalone tiling.
- `feature_extraction/` - Tile dataset and embedding inference pipeline.
- `clam/` - Dataset, CLAM model, training, evaluation, and attention visualization.
- `camil/` - CAMIL context-aware MIL with matching CLAM/LR sampling and training/evaluation diagnostics.
- `notebooks/` - Model usage and exploratory notebook scripts (jupytext format).
- `environment.yml` - Conda environment definition.
- `.devcontainer/` - Containerized development setup.

## Quick Start

### 1) Environment Setup

From repository root:

```bash
conda env create -f environment.yml
conda activate wsi-env
```

If you use the devcontainer, dependencies are defined in:
`.devcontainer/Dockerfile` and `.devcontainer/requirements.txt`.

### 2) Select an effective magnification

Run from the repository root in the Dev Container. The extractors read the
existing `data/HE-MYO/Processed/<class>/<slide>/` crops and `*_tiles.csv`
selections in place. Keep both files together. No additional segmentation or
tissue selection is needed.

```bash
# Check calibration and estimate storage without writing files or loading weights
python feature_extraction/inference_uni2h.py --magnification 20 --dry-run

# Extract one scale per command. With no flag the default is 20×.
python feature_extraction/inference_uni2h.py --magnification 20
python feature_extraction/inference.py --magnification 10
python feature_extraction/inference_genbio.py --magnification 5
```

| `--magnification` | Read width at native 20× | Read width at native 40× |
|---|---:|---:|
| `5` | 896 px | 1,792 px |
| `10` | 448 px | 896 px |
| `20` | 224 px | 448 px |
| `40` | Skip and report slide | 224 px |
| `native` | 224 px | 224 px |

All models receive 224 × 224 pixels. The native read width is 224 times the
scanner objective divided by the requested magnification. Larger windows
are downsampled once. A fixed target gives similar physical fields of view
on both scanners. `native` deliberately retains the original 20× or 40×
resolution of each slide. The extractor never upscales.

The first extraction matches each slide folder exactly, including spaces, to
one original NDPI under `data/HDD/Data/HE-MYO/Raw/`. Both OME pixel spacings
are checked against the scan. A missing OME value comes from the NDPI header.
Ambiguity, conflicting calibration or unsupported native resolution stop the
run. The first non-dry run caches verified scan headers in
`Processed/.calibration.json`. Use `--refresh-calibration` after changing the
originals. The crop calibration is checked on every run.

### 3) Reuse selections and resume extraction

The original 448-pixel selections bound the eligible area. The code reuses
complete 448-pixel windows in CSV order. For 224-pixel windows it subdivides
each selected region and retains complete children with at least 25% of
pixels passing the existing HSV tissue mask. For 896 or 1,792 pixels it
merges complete 2 × 2 or 4 × 4 groups. It chooses the non-overlapping grid
alignment with the most valid groups, breaking ties by the smallest vertical
then horizontal offset. Gaps remain excluded. Empty crops are reported and
get no tensor.

Every encoder uses the same derived grid for a given target. To create or
inspect grids before inference, run the optional tiling command. Its dry run
estimates float32 tensor storage for all three encoders. Estimates for new
224-pixel grids are upper bounds before HSV filtering. Allow additional room
for QC, metadata and file headers.

```bash
python segmentation/create_tiles.py --magnification 40 --dry-run
python segmentation/create_tiles.py --magnification native
```

The following files can coexist in the same slide folder.

```text
tissue_001.ome.tiff                  # original crop
tissue_001_tiles.csv                 # original 448-pixel selections
tissue_001_tiles_10x.csv             # derived centers in level-zero pixels
tissue_001_tiles_10x.json            # calibration, window and selection checksums
tissue_001_features_uni2h_10x.pt     # one row per derived center
tissue_001_features_uni2h_10x.json   # model, target, grid and tensor checksums
tissue_001_features_uni2h_20x.pt
tissue_001_features_uni2h_native.pt
```

Each center is read from `(x - side/2, y - side/2)`. Inspect the outlines in
`data/HE-MYO/Quality_controls/create_tiles/<scale>/<class>/<slide>/`.
Rerun the same command after interruption. The extractor checks the original
selection, calibration, derived coordinates, row order and tensor integrity.
Investigate stale files before regenerating affected scale-specific outputs.
Never rename an old tensor to match a new scale.

Use `--processed-root` (alias `--input-root`) for another working dataset,
`--raw-root` for the NDPI collection and `--qc-root` for previews. To select a
subset, repeat `--crop 'Class/Slide/name.ome.tiff'`. Encoder commands accept
`--batch-size` and `--num-workers`. H-Optimus uses `models/H-Optimus-0.pth`.
UNI2-h uses `models/uni2-h.pth` when available, otherwise Hugging Face.
GenBio loads `genbio-ai/genbio-pathfm` with its remote model code enabled.

### 4) Train and visualize

After completing an extraction, choose the matching pair of settings in
the CLAM, CAMIL, logistic regression, DG-SSM-MIL or PANTHER configuration.

```yaml
feature_model: uni2h
magnification: 20
```

Leave `data_root` pointed at `Processed`. Use the same magnification for
training, evaluation and visualization. Each classifier selects one exact
feature suffix and its matching grid. Heatmaps use each crop's native read
width from the grid JSON. Check the reported cohort when comparing scales,
especially 40× and 5×. Avoid training on a partially extracted dataset.

```bash
python -m clam.train --config clam/config.yml
python -m clam.evaluate --config clam/config.yml
python -m clam.visualize_attention --config clam/config.yml
```

A different checkpoint magnification raises an error. For historical untagged
features and checkpoints, use `magnification: null` with the matching legacy
dataset. The optional visualization flag `--legacy-tile-offset` accounts for
the old upper-left reads. Never apply it to a new centered grid.

### CAMIL

CAMIL uses the existing feature tensors and tile coordinates with CLAM-compatible
slide splits and tile sampling. Configure `camil/config.yaml`, then run:

```bash
python -m camil.train --config camil/config.yaml
python -m camil.evaluate --config camil/config.yaml
```

See [camil/README.md](camil/README.md) for architecture fidelity, configuration,
checkpoints, diagnostic outputs, and synthetic tests.

### DG-SSM-MIL

The `dg_ssm_mil/` workflow implements the dynamic graph equations and
Bi-SSM-vision block from Ding et al. (2025) for the five-class tissue task. It
uses the same feature tensors and coordinate CSV files as CLAM and supports
H-Optimus, UNI2-H, and GenBio through `dg_ssm_mil/config.yml`.

```bash
# One Monte Carlo repeat (useful for development)
python -m dg_ssm_mil.train --repeat-index 0

# All configured repeats (paper protocol defaults to 10)
python -m dg_ssm_mil.train

python -m dg_ssm_mil.evaluate
python -m dg_ssm_mil.visualize_attention --split test
python -m dg_ssm_mil.test_integration
```

The paper-faithful defaults use an 8-neighbor spatial graph, six dynamic
neighbors, raw Euclidean coordinates, Adam with learning rate `2e-4` and weight
decay `1e-5`, and slide-grouped 8:1:1 train/validation/test splits. Memory-saving
tile caps and weighted sampling remain optional project extensions. The
devcontainer supplies the required CUDA-compatible PyTorch Geometric,
`torch-cluster`, and `mamba-ssm` packages.

## Configuration

- Main CLAM configuration: `clam/config.yml`
- Default model/data settings in code currently use project-local absolute paths.
- Before running on a new machine, update path values in scripts/config as needed.

## Outputs

Typical generated artifacts include:

- `*_features_<model>_<scale>.pt` - per-tile feature embeddings per tissue
- `*_tiles_<scale>.csv` - derived tile center coordinates
- `checkpoints/best_model.pth` - best training checkpoint
- evaluation reports and confusion matrices under the configured results directory
- attention heatmaps under the configured visualization output directory

## Intended Use and Disclaimer

This software is intended for **research and decision-support workflows** in computational pathology. It is **not** a certified medical device and must **not** be used as a standalone diagnostic system. Any clinical or translational use requires independent validation, expert pathology oversight, and compliance with applicable regulations (for example, data-protection and medical-device requirements).

## Contributing

Contributions that improve reproducibility, path configurability, and clinical interpretability are welcome. Please open an issue or pull request with a clear description of the problem and proposed change.
