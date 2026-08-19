# Data Preparation

## Expected Root

Set `PROJECT_ROOT` to the repository root and place data under:

```text
${PROJECT_ROOT}/data
```

## Expected Datasets

- USPTO-50K related files under `data/uspto_50k`
- USPTO-Full related files under `data/uspto_full`

For USPTO-50K reproduction, place the mapped reaction CSV files at:

```text
data/uspto_50k/raw/raw_train.csv
data/uspto_50k/raw/raw_val.csv
data/uspto_50k/raw/raw_test.csv
```

Each CSV must contain `reactants>reagents>production` and `class`; reaction
SMILES must retain atom maps. The three-seed benchmark in this repository only
reproduces USPTO-50K. USPTO-Full support remains available but is not part of
that benchmark.

## Processed Artifacts

During preprocessing/training, the project may generate processed files such as:

- token or graph vocab artifacts
- cached dataset tensors
- label mapping files

Keep generated artifacts out of version control.

## Data License

Ensure your usage and redistribution of any dataset follow its original license terms.
