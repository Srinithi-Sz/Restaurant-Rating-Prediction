"""Metrics, comparison charts and feature importance."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from src.data_preprocessing import OUTPUT_DIR, RANDOM_STATE
from src.exploratory_data_analysis import save_plot


def score(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_true, y_pred)}


def evaluate_models(models, X_train, X_test, y_train, y_test):
    """Compare models on the test set; cross-validation checks stability."""
    folds = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=folds,
                             scoring="neg_root_mean_squared_error")
        rows.append({"Model": name, **score(y_test, model.predict(X_test)),
                     "CV_RMSE": -cv.mean()})
    # Reference point: always predict the training average.
    baseline = DummyRegressor().fit(X_train, y_train)
    rows.append({"Model": "Baseline (mean)", **score(y_test, baseline.predict(X_test)),
                 "CV_RMSE": np.nan})
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False, float_format="%.4f")
    return results


def plot_results(results, y_test, predictions, best_name):
    """Comparison, actual-vs-predicted and residual charts."""
    long = results.melt("Model", ["MAE", "RMSE", "R2"], "Metric", "Value")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=long, x="Metric", y="Value", hue="Model")
    save_plot("09_model_comparison.png", "Model Performance (lower MAE/RMSE, higher R2)",
              "Metric", "Value")

    plt.figure(figsize=(7, 6))
    sns.scatterplot(x=y_test, y=predictions, alpha=0.4, s=15)
    limits = [y_test.min(), y_test.max()]
    plt.plot(limits, limits, "r--", label="Perfect prediction")
    plt.legend()
    save_plot("10_actual_vs_predicted.png", f"Actual versus Predicted ({best_name})",
              "Actual rating", "Predicted rating")

    plt.figure(figsize=(9, 5))
    sns.scatterplot(x=predictions, y=y_test - predictions, alpha=0.4, s=15)
    plt.axhline(0, color="red", linestyle="--")
    save_plot("11_residuals.png", f"Residual Analysis ({best_name})",
              "Predicted rating", "Residual (actual - predicted)")


def feature_importance(models, best_name, X_test, y_test):
    """Importance per original column.

    Permutation importance (drop in test R2 when a column is shuffled) works for
    any model. Random Forest importance is added for reference. Linear
    Regression coefficients are saved separately.
    """
    perm = permutation_importance(models[best_name], X_test, y_test, scoring="r2",
                                  n_repeats=10, random_state=RANDOM_STATE)
    table = pd.DataFrame({"Feature": X_test.columns,
                          "Permutation_importance": perm.importances_mean,
                          "Std": perm.importances_std})

    forest = models["Random Forest"]
    prep = forest.named_steps["preprocessor"]
    values = forest.named_steps["model"].feature_importances_
    tree = {}
    for block, _, columns in prep.transformers_:
        if block not in prep.output_indices_ or block == "remainder":
            continue
        part = values[prep.output_indices_[block]]
        if block == "cuisine":
            tree["Cuisines"] = part.sum()
        elif block == "categorical":
            encoder = prep.named_transformers_[block].named_steps["onehot"]
            start = 0
            for i, column in enumerate(columns):
                infrequent = encoder.infrequent_categories_[i]
                width = len(encoder.categories_[i])
                if infrequent is not None:
                    width += 1 - len(infrequent)
                tree[column] = part[start:start + width].sum()
                start += width
        else:
            tree.update(zip(columns, part))
    table["Random_forest_importance"] = table["Feature"].map(tree)
    table = table.sort_values("Permutation_importance", ascending=False)
    table.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False, float_format="%.4f")

    linear = models["Linear Regression"]
    pd.DataFrame({
        "Encoded_feature": linear.named_steps["preprocessor"].get_feature_names_out(),
        "Coefficient": linear.named_steps["model"].coef_,
    }).sort_values("Coefficient", key=abs, ascending=False).to_csv(
        OUTPUT_DIR / "linear_coefficients.csv", index=False, float_format="%.4f")

    plt.figure(figsize=(9, 6))
    sns.barplot(data=table, x="Permutation_importance", y="Feature")
    save_plot("12_feature_importance.png", f"Feature Importance ({best_name})",
              "Drop in test R2 when shuffled", "Feature")
    return table
