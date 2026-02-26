# Minimal ML Project

This repository contains a small, dependency-free linear regression workflow:

- `train.py`: trains a linear model from CSV data
- `predict.py`: loads the saved model and predicts for one input
- `utils.py`: shared parsing, fitting, and prediction helpers

## Data Format

Use a 2-column CSV file with:

- column 1: feature (`x`)
- column 2: target (`y`)

Header row is optional.

Example (`data.csv`):

```csv
x,y
1,2
2,4
3,6
4,8
```

## Train

```bash
python train.py --data data.csv --model-out model.json
```

## Predict

```bash
python predict.py --model model.json --x 5
```

Expected output format:

```text
prediction=<value>
```
