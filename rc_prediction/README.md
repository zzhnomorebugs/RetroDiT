# Reaction-center prediction

This isolated package trains TorchDrug's edge-and-node
`CenterIdentification` model and exports reaction-center predictions as atom
permutation JSON files consumed directly by RetroDiT.

## Separate environment

RC prediction requires Python 3.10, PyTorch 2.1, and TorchDrug 0.2.1. It is not
compatible with the newer PyTorch / PyG environment used to train and sample
RetroDiT. Run the two stages in separate shells or scheduler jobs.

After creating the separate environment, RC commands can be verified with:

```bash
conda activate torchdrug
cd rc_prediction
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest
python -m torchdrug_pred.cli --help
```

For a portable installation, create a fresh Python 3.10 environment and install
this directory. Do not install it into the RetroDiT environment.

## Data preprocessing

The input CSV must contain `id`, `class`, and
`reactants>reagents>production`. Reaction SMILES must retain atom maps.

```bash
python -m torchdrug_pred.cli preprocess \
  --input-csv /path/to/raw_train.csv \
  --output-path data/processed/train.pt \
  --dataset 50k
```

Repeat for validation and test. The resulting `.pt` files can be reused by all
seed runs.

## Training and export

```bash
python -m torchdrug_pred.cli train_eval_export \
  --train-path data/processed/train.pt \
  --valid-path data/processed/valid.pt \
  --test-path data/processed/test.pt \
  --output-dir outputs/rc_seed42 \
  --hidden-dims 256 256 256 256 256 256 \
  --batch-size 64 \
  --epochs 20 \
  --seed 42 \
  --strict-root-top-k 7 \
  --export-policies strict_root \
  --temperature 1.25 \
  --root-aggregation split_edge \
  --export-splits test
```

The exporter writes the direct RetroDiT schema:

```json
{
  "canonical_product_smiles": {
    "0_1_2_3": 0.75,
    "1_0_2_3": 0.25
  }
}
```

Use the output in RetroDiT with
`data.external_perm_paths.test=/path/to/prediction.json`.
