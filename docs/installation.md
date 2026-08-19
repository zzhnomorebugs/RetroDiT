# Installation

## Two separate environments

Reaction-center prediction and RetroDiT training are not environment-compatible
and must be run separately. Do not combine their requirements in one
environment.

### RetroDiT training and sampling

- Linux
- Python 3.11
- Conda
- CUDA-compatible PyTorch environment if training on GPU

## Setup

```bash
bash create_pytorch_env.sh retrodit
conda activate retrodit
```

If you do not use the `retrodit` environment name, update script usage accordingly.

The development version was additionally verified with the existing `pytorch`
environment: Python 3.12.4, PyTorch 2.13.0, PyG 2.7.0, and Lightning 2.5.2.
No package installation is required when using that environment.

### Reaction-center prediction

Use a separate Python 3.10 environment containing PyTorch 2.1.2, TorchDrug
0.2.1, torch-scatter 2.1.2, torch-cluster 1.6.3, and rdkit-pypi 2022.9.5.
See `rc_prediction/README.md` and `rc_prediction/requirements.txt`.

For example:

```bash
conda activate torchdrug
cd rc_prediction
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m torchdrug_pred.cli --help
```

Return to the separate `pytorch` environment before running RetroDiT training
or sampling.

## Notes

- `create_pytorch_env.sh` can optionally install system packages when `INSTALL_SYSTEM_PACKAGES=1`.
- `flash_attn` installation in the script uses a local wheel name. Replace it with your own compatible wheel if needed.
- If you do not have `sudo` permission, keep `INSTALL_SYSTEM_PACKAGES=0`.
