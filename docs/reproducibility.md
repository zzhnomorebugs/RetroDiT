# Reproducibility

This file maps paper experiments to repository scripts and key overrides.

## Script Index

- USPTO-50K RC-all training:
  - `scripts/grid_dit_model_scale_rc_all.sh`
- USPTO-50K canonical-order training:
  - `scripts/uspto_50k_canonical_order.sh`
- USPTO-50K shuffled-order training:
  - `scripts/grid_dit_model_scale_shuffle.sh`
- USPTO-Full RC-all training:
  - `scripts/dit_uspto_full_rc_all.sh`
- USPTO-Full canonical-order training:
  - `scripts/dit_uspto_full_cano.sh`
- USPTO-50K prediction sampling:
  - `scripts/dit_uspto_50k_rc_all_sampling_pred.sh`
  - `scripts/grid_dit_model_scale_rc_all_sampling_pred.sh`

## Recommended Tracking

For each reported run, save:

- script name
- git commit hash
- full Hydra overrides
- checkpoint path
- evaluation metric summary

## Three-seed USPTO-50K benchmark

The reference repeated experiment uses seeds `0`, `1`, and `42`:

- RC predictor: one GPU per seed
- RetroDiT training: eight GPUs per seed
- RetroDiT sampling: eight GPUs per seed
- USPTO-50K `n_dummy`: `10` for preprocessing, training, and sampling
- RC policy: strict root top-7, temperature 1.25, split-edge aggregation
- reported uncertainty: sample standard deviation across the three seeds

Run scripts and the machine-readable summarizer are in
`scripts/experiments/seed_benchmark/`. USPTO-Full is intentionally excluded
from this repeated experiment.

## Notes

Training/evaluation outcomes can vary with hardware, distributed settings, and software versions.
