# RetroDiT

Official codebase for the ICML 2026 paper on RetroDiT.

## Overview

This repository contains training and sampling code for retrosynthesis with diffusion transformers.

## Repository Structure

- `src/`: core training and evaluation entrypoints
- `configs/`: Hydra configs for experiments, data, model, and runtime paths
- `scripts/`: launch scripts for common experiment settings
- `docs/`: setup, data, checkpoint, and reproducibility notes

## Quick Start

### 1) Environment

Use the provided environment script:

```bash
bash create_pytorch_env.sh retrodit
conda activate retrodit
```

If your environment name is not `retrodit`, activate your chosen environment explicitly.

Detailed notes: `docs/installation.md`.

### 2) Data Preparation

Prepare dataset files under `${PROJECT_ROOT}/data` using the expected directory layout and filenames.

Detailed notes: `docs/data_preparation.md`.

### 3) Training

Set required environment variables and launch one of the scripts:

```bash
export PROJECT_ROOT=/path/to/retro_icml2026_submission
export CONDA_PATH=/path/to/miniconda3
export NODE_COUNT=1
export NODE_RANK=0
export PROC_PER_NODE=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=6000

bash scripts/grid_dit_model_scale_rc_all.sh
```

More commands: `docs/training_and_sampling.md`.

### 4) Sampling / Prediction

Sampling scripts require a checkpoint path:

```bash
export CKPT_PATH=/path/to/model.ckpt
bash scripts/dit_uspto_50k_rc_all_sampling_pred.sh
```

Checkpoint notes: `docs/checkpoints_and_models.md`.

## Reproducibility

See `docs/reproducibility.md` for experiment-to-script mapping and recommended overrides.

## Citation

Citation will be added by the maintainers.

## License

See `LICENSE`.
