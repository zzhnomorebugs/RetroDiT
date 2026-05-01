# Installation

## Recommended Environment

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

## Notes

- `create_pytorch_env.sh` can optionally install system packages when `INSTALL_SYSTEM_PACKAGES=1`.
- `flash_attn` installation in the script uses a local wheel name. Replace it with your own compatible wheel if needed.
- If you do not have `sudo` permission, keep `INSTALL_SYSTEM_PACKAGES=0`.
