"""Linear regression model for house price prediction.

This script trains a simple linear regression model on housing-style data,
prints evaluation metrics, and saves a visualization of the model quality.
The implementation is structured so it can be imported in tests or reused in
other scripts.
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def load_dataset():
    """Load a housing-style dataset or fall back to a synthetic sample."""
    try:
        from sklearn.datasets import load_boston

        boston = load_boston()
        X = pd.DataFrame(boston.data, columns=boston.feature_names)
        y = pd.Series(boston.target, name="Price")
        return X, y, "Boston Housing Dataset"
    except Exception:
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            {
                "RM": rng.uniform(3, 9, 100),
                "LSTAT": rng.uniform(2, 40, 100),
                "AGE": rng.uniform(0, 100, 100),
                "DIS": rng.uniform(1, 12, 100),
                "RAD": rng.choice([1, 3, 5, 6], 100),
                "TAX": rng.uniform(200, 700, 100),
            }
        )
        y = 10 + 5 * X["RM"] - 0.5 * X["LSTAT"] + 0.01 * X["AGE"] + rng.normal(0, 5, size=len(X))
        y = pd.Series(y, name="Price")
        return X, y, "Sample House Price Dataset"


def preprocess_data(X, y):
    """Clean, filter, and scale the feature matrix."""
    X = X.copy()
    y = y.copy()

    X = X.fillna(X.mean())

    Q1 = y.quantile(0.25)
    Q3 = y.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    mask = (y >= lower_bound) & (y <= upper_bound)
    X = X.loc[mask].copy()
    y = y.loc[mask].copy()

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
    return X_scaled, y


def split_dataset(X_scaled, y):
    """Split the data into train and test sets."""
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)


def train_model(X_train, y_train):
    """Train the linear regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Compute regression metrics and cross-validation scores."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")

    metrics = {
        "train_mse": train_mse,
        "test_mse": test_mse,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_r2": train_r2,
        "test_r2": test_r2,
    }
    return metrics, cv_scores, y_train_pred, y_test_pred


def save_visualizations(model, X_columns, y_test, y_test_pred, output_path):
    """Create and save a 2x2 visualization suite."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].scatter(y_test, y_test_pred, alpha=0.6, edgecolors="k")
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    axes[0, 0].set_xlabel("Actual Price")
    axes[0, 0].set_ylabel("Predicted Price")
    axes[0, 0].set_title("Actual vs Predicted Prices (Test Set)")
    axes[0, 0].grid(True, alpha=0.3)

    residuals = y_test - y_test_pred
    axes[0, 1].scatter(y_test_pred, residuals, alpha=0.6, edgecolors="k")
    axes[0, 1].axhline(y=0, color="r", linestyle="--", lw=2)
    axes[0, 1].set_xlabel("Predicted Price")
    axes[0, 1].set_ylabel("Residuals")
    axes[0, 1].set_title("Residual Plot (Test Set)")
    axes[0, 1].grid(True, alpha=0.3)

    coeff_data = pd.DataFrame({"Feature": X_columns, "Coefficient": model.coef_}).sort_values("Coefficient")
    colors = ["red" if value < 0 else "green" for value in coeff_data["Coefficient"]]
    axes[1, 0].barh(coeff_data["Feature"], coeff_data["Coefficient"], color=colors)
    axes[1, 0].set_xlabel("Coefficient Value")
    axes[1, 0].set_title("Feature Coefficients")
    axes[1, 0].grid(True, alpha=0.3, axis="x")

    axes[1, 1].hist(residuals, bins=20, edgecolor="black", alpha=0.7)
    axes[1, 1].set_xlabel("Residuals")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].set_title("Distribution of Residuals")
    axes[1, 1].axvline(x=0, color="r", linestyle="--", lw=2)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Run the full training and evaluation workflow."""
    print("=" * 80)
    print("LINEAR REGRESSION MODEL FOR HOUSE PRICE PREDICTION")
    print("=" * 80)

    print("\n[STEP 1] Loading Dataset...")
    X, y, dataset_name = load_dataset()
    print(f"Dataset: {dataset_name}")
    print(f"Shape: {X.shape}")
    print("\nFirst few rows:")
    print(X.head())
    print("\nTarget variable (Price) statistics:")
    print(y.describe())

    print("\n[STEP 2] Exploratory Data Analysis...")
    print("\nDataset Info:")
    print(f"Features: {list(X.columns)}")
    print(f"Missing values in features:\n{X.isnull().sum()}")
    print(f"Missing values in target: {y.isnull().sum()}")

    correlations = pd.DataFrame(
        {
            "Feature": X.columns,
            "Correlation with Price": [X[col].corr(y) for col in X.columns],
        }
    ).sort_values("Correlation with Price", key=abs, ascending=False)
    print("\nTop Features by Correlation with Price:")
    print(correlations)

    print("\n[STEP 3] Data Preprocessing...")
    print("\nHandling missing values...")
    X_scaled, y_processed = preprocess_data(X, y)
    print("Removing outliers...")
    print(f"Rows after outlier removal: {len(X_scaled)}")

    print("\n[STEP 4] Feature Engineering & Scaling...")
    print("Features have been standardized (mean=0, std=1)")
    print("Feature statistics after scaling:")
    print(X_scaled.describe())

    print("\n[STEP 5] Splitting Data...")
    X_train, X_test, y_train, y_test = split_dataset(X_scaled, y_processed)
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")

    print("\n[STEP 6] Training Linear Regression Model...")
    model = train_model(X_train, y_train)
    print("Model trained successfully!")
    print("\nModel Coefficients:")
    coefficients = pd.DataFrame({"Feature": X_scaled.columns, "Coefficient": model.coef_}).sort_values("Coefficient", key=abs, ascending=False)
    print(coefficients)
    print(f"\nIntercept: {model.intercept_:.4f}")

    print("\n[STEP 7] Model Evaluation...")
    metrics, cv_scores, _, y_test_pred = evaluate_model(model, X_train, X_test, y_train, y_test)
    print(f"\n{'Metric':<20} {'Training':<15} {'Testing':<15}")
    print("-" * 50)
    print(f"{'R² Score':<20} {metrics['train_r2']:<15.4f} {metrics['test_r2']:<15.4f}")
    print(f"{'RMSE':<20} {metrics['train_rmse']:<15.4f} {metrics['test_rmse']:<15.4f}")
    print(f"{'MAE':<20} {metrics['train_mae']:<15.4f} {metrics['test_mae']:<15.4f}")
    print(f"\nCross-Validation R² Scores: {cv_scores}")
    print(f"Mean CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    print("\n[STEP 8] Generating Visualizations...")
    output_path = Path(__file__).resolve().parent / "model_evaluation.png"
    save_visualizations(model, X_scaled.columns, y_test, y_test_pred, output_path)
    print(f"Visualization saved as '{output_path.name}'")

    print("\n[STEP 9] Making Sample Predictions...")
    print("\nSample Predictions (First 10 test samples):")
    print(f"{'Actual Price':<15} {'Predicted Price':<15} {'Error':<15}")
    print("-" * 45)
    for i in range(min(10, len(y_test))):
        actual = y_test.iloc[i]
        predicted = y_test_pred[i]
        error = actual - predicted
        print(f"{actual:<15.2f} {predicted:<15.2f} {error:<15.2f}")

    print("\n[STEP 10] Model Interpretation...")
    equation = f"Price = {model.intercept_:.4f}"
    for feature, coef in zip(X_scaled.columns, model.coef_):
        sign = "+" if coef >= 0 else ""
        equation += f" {sign} {coef:.4f} * {feature}"
    print("\nModel Equation:")
    print(equation)

    print("\nKey Insights:")
    print(f"1. R² Score: {metrics['test_r2']:.4f} - Model explains {metrics['test_r2'] * 100:.2f}% of price variance")
    print(f"2. RMSE: {metrics['test_rmse']:.4f} - Average prediction error")
    print(f"3. Top positive factor: {coefficients.iloc[0]['Feature']} (coefficient: {coefficients.iloc[0]['Coefficient']:.4f})")
    print(f"4. Top negative factor: {coefficients.iloc[-1]['Feature']} (coefficient: {coefficients.iloc[-1]['Coefficient']:.4f})")

    print("\n" + "=" * 80)
    print("RECOMMENDATIONS FOR IMPROVEMENT")
    print("=" * 80)
    print("""
1. FEATURE ENGINEERING:
   - Create polynomial features (e.g., size²)
   - Add interaction terms between features
   - Engineer location-based features

2. ADVANCED MODELING:
   - Try Ridge/Lasso regression for regularization
   - Use Random Forest for non-linear relationships
   - Ensemble methods combining multiple models

3. DATA COLLECTION:
   - Collect more data for better generalization
   - Add more relevant features (proximity to schools, crime rate, etc.)
   - Ensure data quality and handle outliers better

4. MODEL VALIDATION:
   - Use time-series cross-validation for temporal data
   - Test on completely unseen data
   - Perform sensitivity analysis

5. DEPLOYMENT:
   - Save the trained model for production use
   - Create an API for real-time predictions
   - Monitor model performance over time
""")

    print("=" * 80)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)

    return model, metrics


if __name__ == "__main__":
    main()
