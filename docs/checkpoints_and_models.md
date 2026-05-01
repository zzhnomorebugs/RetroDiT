# Checkpoints and External Models

## Training Checkpoints

Training outputs checkpoints under log directories configured by Hydra and script overrides.

For prediction scripts, set:

```bash
export CKPT_PATH=/absolute/path/to/model.ckpt
```

## External Pretrained Models

If an experiment requires external pretrained models, configure the corresponding path override in your launch command.

## Recommended Practice

- Keep checkpoints outside git tracking.
- Record checkpoint source, training config, and metric in your experiment notes.
- Verify model compatibility before sampling.
