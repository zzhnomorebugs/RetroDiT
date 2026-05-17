> **IMPORTANT — Documentation disclaimer:** Supplementary documentation in this repository (including files under `docs/` and related auxiliary guides) was **produced with AI assistance** and is **still being double-checked** for accuracy and completeness. **The code is correct** and, **once the required datasets are downloaded and prepared**, the documented workflows **should run successfully**. We have **already included** the GNN-predicted reaction-center JSON under `data/` (e.g. `data/uspto_50k/test_json/pred_rc_uspto50k.json`, referenced as `data.perm_types` in `scripts/dit_uspto_50k_rc_all_sampling_pred.sh`); documentation for **running GNN prediction yourself** is **still being added** to the code summary. We will **update this repository later this month** to streamline setup and make reproduction **easier**.

---

# RetroDiT: Order Matters in Retrosynthesis

[![Venue: ICML 2026](https://img.shields.io/badge/Venue-ICML%202026-blue.svg)](https://icml.cc/)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official codebase for the ICML 2026 paper: **Order Matters in Retrosynthesis: Structure-aware Generation via Reaction-Center-Guided Discrete Flow Matching**.

## Overview

RetroDiT is a structure-aware template-free framework that encodes the two-stage nature of chemical reactions as a positional inductive bias. By strategically placing reaction center atoms at the sequence head, we transform implicit chemical knowledge into explicit positional patterns.

Coupled with **Discrete Flow Matching**, this approach decouples training from sampling, enabling highly efficient and accurate retrosynthesis.

### Key Highlights

- **State-of-the-Art Performance**: Achieves 61.2% Top-1 accuracy on USPTO-50k and 51.3% on the large-scale USPTO-Full using predicted reaction centers.
- **Exceptional Upper Bound**: With oracle centers, performance reaches 71.1% (USPTO-50k) and 63.4% (USPTO-Full), surpassing foundation models trained on 10 billion reactions with a fraction of the data.
- **Lightning Fast Sampling**: Enables generation in just 20–50 steps, compared to the 500 steps required by prior diffusion methods.
- **Novel Architecture**: Introduces RetroDiT, a graph transformer backbone equipped with Rotary Position Embeddings (RoPE) to effectively capture structural priors.

## Repository Structure

```text
.
├── src/          # Core training, sampling, and evaluation entrypoints
├── configs/      # Hydra configurations for experiments, data, and models
├── scripts/      # Ready-to-use launch scripts for common experiments
└── docs/         # Detailed documentation (setup, data, reproducibility)
```

## Quick Start

### 1. Environment Setup

We recommend conda for dependency consistency. Create and activate the environment:

```bash
bash create_pytorch_env.sh retrodit
conda activate retrodit
```

If you use a different environment name, activate it explicitly. See `docs/installation.md` for details.

### 2. Data Preparation

Download and prepare datasets under `${PROJECT_ROOT}/data`, following the expected layout and filenames described in `docs/data_preparation.md`.

### 3. Training

Set the variables expected by the launch scripts, then run the script for your dataset:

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

`scripts/grid_dit_model_scale_rc_all.sh` runs the USPTO-50k RC-all grid over model sizes. For USPTO-Full RC-all training, use `scripts/dit_uspto_full_rc_all.sh` with the same environment variables.

More options and Hydra overrides: `docs/training_and_sampling.md`.

### 4. Sampling and Prediction

Use the same distributed-related variables as in training, plus `CKPT_PATH`:

```bash
export PROJECT_ROOT=/path/to/retro_icml2026_submission
export CONDA_PATH=/path/to/miniconda3
export NODE_COUNT=1
export NODE_RANK=0
export PROC_PER_NODE=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=6000
export CKPT_PATH=/path/to/model.ckpt

bash scripts/dit_uspto_50k_rc_all_sampling_pred.sh
```

Pre-trained checkpoints (when released): `docs/checkpoints_and_models.md`.

## Reproducibility

See `docs/reproducibility.md` for the mapping from paper experiments to scripts and suggested hyperparameter overrides.

<!-- ## Citation

If you use this code or our work, please cite:

```bibtex
@inproceedings{retrodit2026,
  title={Order Matters in Retrosynthesis: Structure-aware Generation via Reaction-Center-Guided Discrete Flow Matching},
  author={Anonymous Authors},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```

Author details will be updated upon de-anonymization. -->

## License

This project is licensed under the MIT License; see the `LICENSE` file in the repository root.
