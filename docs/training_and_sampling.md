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

## Using predicted reaction centers

First run `rc_prediction` in its separate TorchDrug environment. Then switch to
the RetroDiT environment and pass the direct exported JSON with:

```bash
python -m src.eval \
  experiment=retro \
  data=uspto_50k \
  +model/sde=dfm \
  +model/net=graph_dit/8m \
  ckpt_path=/path/to/model.ckpt \
  data.external_perm_paths.test=/path/to/rc_predictions.json
```

Both the direct exporter schema and the legacy wrapped `gnn_pred_rc` schema are
accepted. Test data are sharded across distributed ranks without padding, so
each USPTO-50K reaction is evaluated exactly once.
