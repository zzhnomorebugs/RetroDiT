# Training and Sampling

## Required Environment Variables for Scripts

All distributed launch scripts in `scripts/` expect:

- `PROJECT_ROOT`
- `CONDA_PATH`
- `NODE_COUNT`
- `NODE_RANK`
- `PROC_PER_NODE`
- `MASTER_ADDR`

Optional:

- `MASTER_PORT` (default `6000`)

Prediction scripts additionally require:

- `CKPT_PATH`

## Example: Train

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

## Example: Sampling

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

## Hydra Overrides

Each script accepts extra Hydra overrides via command tail, for example:

```bash
bash scripts/dit_uspto_full_cano.sh trainer.max_steps=1000 trainer.devices=1
```
