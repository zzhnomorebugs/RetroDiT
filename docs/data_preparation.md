# Data Preparation

## Expected Root

Set `PROJECT_ROOT` to the repository root and place data under:

```text
${PROJECT_ROOT}/data
```

## Expected Datasets

- USPTO-50K related files under `data/uspto_50k`
- USPTO-Full related files under `data/uspto_full`

Use filenames expected by current Hydra configs and loader code.

## Processed Artifacts

During preprocessing/training, the project may generate processed files such as:

- token or graph vocab artifacts
- cached dataset tensors
- label mapping files

Keep generated artifacts out of version control.

## Data License

Ensure your usage and redistribution of any dataset follow its original license terms.
