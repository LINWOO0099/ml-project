# Machine Learning Project

A small, dependency-free linear-regression workflow for training a model from CSV data and making predictions.

## Data format

Use a two-column CSV file with a feature (`x`) and target (`y`). A header row is optional.

## Usage

```bash
python train.py --data data.csv --model-out model.json
python predict.py --model model.json --x 5
```

See the source files and sample data for more details.