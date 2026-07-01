# House Price Prediction Project

This project trains a linear regression model to predict house prices from a set of housing-related features. It is structured as a small, self-contained machine learning project that can be run locally and uploaded to GitHub without extra setup.

## Project Goals
- Load and inspect housing-style data
- Preprocess and scale features
- Train a linear regression model
- Evaluate model performance with standard metrics
- Save a visualization of the results

## Project Structure
- [assign1.py](assign1.py) — main training and evaluation script
- [requirements.txt](requirements.txt) — Python dependencies
- [tests/test_assign1.py](tests/test_assign1.py) — basic smoke tests
- [model_evaluation.png](model_evaluation.png) — generated output chart

## Setup
1. Create and activate a virtual environment (recommended)
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project
```bash
python assign1.py
```

The script will:
1. Load the dataset
2. Show feature statistics
3. Train the regression model
4. Print evaluation metrics
5. Save a chart as model_evaluation.png

## Run Tests
```bash
python -m unittest discover -s tests -v
```

## Dependencies
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

## Notes
- If the Boston Housing dataset is unavailable in the installed scikit-learn version, the script will automatically use a synthetic sample dataset so the project still runs.
- The project is ready to be pushed to GitHub as a standalone portfolio project.
