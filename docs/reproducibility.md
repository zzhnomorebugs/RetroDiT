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

## Notes

Training/evaluation outcomes can vary with hardware, distributed settings, and software versions.
