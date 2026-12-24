"""Run the complete project: python main.py"""
import sys

import matplotlib

matplotlib.use("Agg")  # save charts without opening windows

from src.data_preprocessing import (MODEL_PATH, OUTPUT_DIR, clean_data, inspect_data,
                                    load_data, split_data)
from src.exploratory_data_analysis import run_eda
from src.model_evaluation import evaluate_models, feature_importance, plot_results
from src.model_training import save_model, train_models
from src.prediction import EXAMPLE, predict_rating


def main():
    print("1. Loading data")
    raw = load_data()
    info = inspect_data(raw)
    print(info["dtypes"].to_string())
    for key, value in info.items():
        if key != "dtypes":
            print(f"   {key}: {value}")

    print("2. Cleaning data")
    rated, removed = clean_data(raw)
    print(f"   Removed {removed} unrated restaurants; {len(rated)} remain")

    print("3. Exploratory data analysis")
    run_eda(raw, rated)

    print("4. Training models")
    X_train, X_test, y_train, y_test = split_data(rated)
    print(f"   Train: {len(X_train)}  Test: {len(X_test)}")
    models = train_models(X_train, y_train)

    print("5. Evaluating models")
    results = evaluate_models(models, X_train, X_test, y_train, y_test)
    print(results.round(4).to_string(index=False))
    best = next(name for name in results["Model"] if name in models)
    plot_results(results, y_test, models[best].predict(X_test), best)

    print("6. Feature importance")
    table = feature_importance(models, best, X_test, y_test)
    print(table.round(4).to_string(index=False))

    print("7. Saving the best model")
    save_model(models[best])

    print(f"\nBest model: {best}")
    print(f"Model: {MODEL_PATH}\nOutputs: {OUTPUT_DIR}")
    print(f"Example prediction: {predict_rating(EXAMPLE):.1f} out of 5")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
