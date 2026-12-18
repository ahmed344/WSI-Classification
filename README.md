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
- **Feature extraction** produces calibrated native-20× embeddings for H-Optimus, UNI2-h and GenBio.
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

### 2) Check calibration

Run the following commands at the repository root in the Dev Container.
The existing `data/HE-MYO/Processed/<class>/<slide>/*.ome.tiff` crops preserve
level-zero pixels. Keep these crops in place. The first run needs the HDD at
`data/HDD/Data/HE-MYO/Raw/`. Each slide folder must match exactly one NDPI
filename stem, including any spaces. The dry run validates every crop without
writing files, loading model weights or running inference.

```bash
python segmentation/create_tiles.py --dry-run --refresh-calibration
```

| Original objective | Expected native µm/px | Level-zero read and stride | Model input |
|---|---:|---:|---:|
| 20× | 0.46 | 224 × 224 | 224 × 224 unchanged |
| 40× | 0.23 | 448 × 448 | 224 × 224 after resizing |

Both footprints span about 103 µm per side. These thresholds are specific to
the HE-MYO scanners. The resolver checks both axes, requires NDPI pixel spacing
within 5% of the expected value and accepts up to 0.5% disagreement with OME
spacing. Missing OME values use the original header. Unsupported, missing or
ambiguous scans and conflicting calibration stop extraction before inference.

### 3) Generate corrected grids and features

Each encoder creates its own missing grids and QC previews, so the standalone
tiling command is optional. Run the desired encoder commands sequentially.

```bash
python segmentation/create_tiles.py
python feature_extraction/inference.py
python feature_extraction/inference_uni2h.py
python feature_extraction/inference_genbio.py
```

H-Optimus uses `models/H-Optimus-0.pth`. UNI2-h uses `models/uni2-h.pth`
when present, otherwise the existing Hugging Face model. GenBio uses the
Hugging Face `genbio-ai/genbio-pathfm` loader with its remote model code enabled.
Model downloads require access to the relevant repositories.

All commands accept `--input-root`, `--raw-root`, `--output-root`, `--qc-root`
and repeatable `--crop 'Class/Slide/name.ome.tiff'` selections. Give a pilot
its own output and QC roots. Encoder runs also accept `--batch-size` and
`--num-workers`. A successful non-dry preflight caches verified headers by
slide and raw root in the output directory. Use `--refresh-calibration`
after changing the originals. The OME crop is checked on every run.

```text
data/HE-MYO/Processed_v2/<class>/<slide>/
  tissue_001.ome.tiff              # relative link to the original crop
  tissue_001_tiles.csv             # id,x,y in row-major order
  tissue_001_tiles.json            # calibration, window and CSV checksum
  tissue_001_features_uni2h.pt     # one feature row per CSV row
  tissue_001_features_uni2h.json   # model, grid and tensor checksums
```

The CSV stores centers in level-zero crop pixels. The mask and encoder read
the same complete square starting at `(x - side/2, y - side/2)`. Right and
bottom remainders are excluded. The HSV mask keeps windows with at least
25% accepted pixels. Inspect actual tile outlines under
`data/HE-MYO/Quality_controls/create_tiles_v2/<class>/<slide>/`.

Rerun the same command after interruption. The extractor checks the crop,
grid, row order, feature dimensions and checksums before skipping a tensor.
If validation fails, investigate the reported crop or choose a fresh output
directory. Keep each CSV, metadata file and tensor together. The original
`Processed` tree remains unchanged.

### 4) Train and visualize

The existing model configs still point to the original dataset. After a
complete extraction for your selected encoder, set `data_root` in the
corresponding config to the new tree and match `feature_model` to
`hoptimus`, `uni2h` or `genbio`. For example, copy `clam/config.yml` to
`clam/config_v2.yml` and update these keys.

```yaml
data_root: ../data/HE-MYO/Processed_v2
output_dir: ../data/HE-MYO/Results_v2
feature_model: uni2h
```

Use the new config for training and the resulting checkpoint for evaluation
and heatmaps. Old checkpoints can retain their original data paths. Avoid
training on a partial run because datasets discover bags from saved tensors.

```bash
python -c 'from clam.train import train; train("clam/config_v2.yml")'
python -c 'from clam.evaluate import evaluate_checkpoint; evaluate_checkpoint("clam/config_v2.yml")'
python -m clam.visualize_attention --config clam/config_v2.yml
```

CLAM, CAMIL, logistic regression, DG-SSM-MIL and PANTHER read the native
window size from each crop's `*_tiles.json`. The configured visualization
tile size applies to legacy files only. For historical 448-pixel reads
that used CSV coordinates as upper-left corners, add `--legacy-tile-offset`
to the visualization command. This moves the displayed and exported centers
224 pixels right and down while leaving source CSVs and model inputs intact.
This option is rejected for corrected grids. It cannot change the tissue
content or magnification of historical embeddings.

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

- `*_features_<model>.pt` - per-tile feature embeddings per tissue
- `*_tiles.csv` - tile center coordinates
- `checkpoints/best_model.pth` - best training checkpoint
- evaluation reports and confusion matrices under the configured results directory
- attention heatmaps under the configured visualization output directory

## Intended Use and Disclaimer

This software is intended for **research and decision-support workflows** in computational pathology. It is **not** a certified medical device and must **not** be used as a standalone diagnostic system. Any clinical or translational use requires independent validation, expert pathology oversight, and compliance with applicable regulations (for example, data-protection and medical-device requirements).

## Contributing

Contributions that improve reproducibility, path configurability, and clinical interpretability are welcome. Please open an issue or pull request with a clear description of the problem and proposed change.
