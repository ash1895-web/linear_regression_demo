# Linear Regression Demo: Salary Predictor

A small linear regression project that predicts a developer's yearly salary from their years of work experience, trained on the Stack Overflow Developer Survey.

`SalaryPredictor.py` reads the survey results, keeps the rows with a plausible salary and work experience, fits a scikit-learn `LinearRegression` model, and saves it to `salary_model.pkl`.

## Live demo

**https://linear-regression-demo-bibc.onrender.com**

The app may take more than a minute to load if the server is waking up from sleep.

## Prerequisites

- Python 3 (the project was built with Python 3.14)
- Git

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/ash1895-web/linear_regression_demo.git
cd linear_regression_demo
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with `.venv\Scripts\activate` instead.

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the training data

The training data is not part of this repository because the file is too large (about 120 MB). Download it from the Stack Overflow Developer Survey page:

**https://survey.stackoverflow.co/**

1. Download the full data set (CSV) as a zip file.
2. Unzip it.
3. Create a `data` folder in the project root and copy `survey_results_public.csv` into it.

The project should then look like this:

```
linear_regression_demo/
├── data/
│   └── survey_results_public.csv
├── SalaryPredictor.py
├── requirements.txt
└── README.md
```

The script uses two columns from this file: `WorkExp` (years of work experience) and `ConvertedCompYearly` (yearly salary in USD).

### 5. Train the model

```bash
python SalaryPredictor.py
```

This creates `salary_model.pkl` in the project root.

## Using the trained model

```python
import pickle

import pandas as pd

with open('salary_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Predict the yearly salary for someone with 5 years of work experience
print(model.predict(pd.DataFrame({'WorkExp': [5]})))
```

## How the data is filtered

Before training, the script keeps only the rows where:

- `ConvertedCompYearly` is between 30,000 and 500,000 USD
- `WorkExp` is less than 60 years

This removes outliers and rows where either value is missing.

## Notes

- The data files (`data/*.csv`), the trained model (`*.pkl`), notebooks (`*.ipynb`) and the virtual environment (`.venv`) are listed in `.gitignore`, so they are not committed. Each user downloads the data and trains the model locally.
- `requirements.txt` includes `ipykernel` and `matplotlib` so that you can explore the data in your own Jupyter notebook.
