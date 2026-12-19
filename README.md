# SWEMLS Coursework 1: Training

This repository contains a submission for **SWEMLS Coursework 1**.
The model is to predict whether **acute kidny injury** is present for each patient record.

The model reads patient record from a CSV file and produce `aki.csv` with single colum `aki`:
- `y` = AKI present
- `n` = AKI not present

---

## Directory

- `model.py`: Load training data and test data, train a model with training data and make prediction against test data, output result in `aki.csv`.
- `test_model.py`: Test for `model.py`, carry out end-to-end test, ensure the model can run without crush. It also carry out a 5 fold cross-validation test and print accuracy and f3 score for each fold at the terminal.
- `requirements.txt`: Pythjon dependencies required to run the model
- `Dockerfile`: Used to build and run the model in Docker

---

## How to run

### Option A: Run locally

1) Install dependencies:
```bash
pip install -r requirement.txt
```

2) Run the model
```bash
python3 model.py --train training.csv --input test.csv
```
or
```bash
python model.py --train training.csv --input test.csv
```

Arguments:
- `--train` = path of training CSV (default: `/data/training.csv`)
- `--input` = path of test CSV (default: `test.csv`)
- `--output` = path of output CSV (default: `aki.csv`)

Without specifying training data location, it will in default read training.csv in `/data` folder, and if there is no data folder, the program would end immediatly since it can't find the training data or test data.

### Option B: Run on Docker

1) Build the image
```bash
docker build -t coursework1 .
```

2) Run the container
```bash
docker run --rm -v ${PWD}:/data coursework1
```

The container will:
- read: `/data/training.csv`
- read: `/data/test.csv`
- write: `/data/aki.csv`
---

### Run the model test
```bash
python -m unittest -v test_model.py
```
It will check if model can be trained and predict result, the accuracy and F3 will be printed in the terminal.


## Dependencies
All dependencies are included in `requirement.txt`.

Main libraries used:
- `numpy`: Used for fast numerical operations, such as arrays, filtering invalid value and vectorised statistics.
- `pandas`: Used to read and write CSVs and handle data in the table.
- `scikit-learn`: Used to build the end-to-end ML pipeline, imputatuin, scaling and logistic regression are used.

