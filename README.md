# Restaurant Rating Prediction Using Regression Algorithms

## Overview
A machine learning project that predicts a restaurant's **Aggregate rating** from its location, cuisines, cost, price range, services and vote count.

## Objective
Clean and explore the data, train and compare three regression models, find the most influential features and predict ratings for new restaurants.

## Dataset
`dataset/Dataset.csv`: 9,551 restaurants, 21 columns, 15 country codes. About 91% of rows are from India (country code 1).

- Missing values: 9, all in `Cuisines` (filled with `Unknown`). No duplicate rows.
- 2,148 rows have a rating of 0.0. All are labelled `Not rated` and have at most 3 votes, so they mean "no rating yet", not a bad rating. They are excluded, leaving **7,403** rows.
- Some non-English names contain unreadable characters in the source file.

## Technologies
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib, Jupyter.

## Folder structure
```
Restaurant_Rating_Prediction/
├── dataset/Dataset.csv
├── notebooks/Restaurant_Rating_Analysis.ipynb
├── src/            preprocessing, EDA, training, evaluation, prediction
├── models/best_model.pkl
├── outputs/        visualizations/ and result CSV files
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Algorithms
Linear Regression, Decision Tree Regressor and Random Forest Regressor.

## Preprocessing
- 80/20 train-test split with `random_state=42`
- All encoders and scalers are fitted on training data only (scikit-learn pipelines)
- Log transform for `Average Cost for two` and `Votes`; scaling for Linear Regression
- One-hot encoding for categories (rare values grouped)
- One 0/1 column for each common cuisine, plus a cuisine count
- **Leakage prevention:** `Rating text` and `Rating color` are derived from the rating and are not used
- Also excluded: `Restaurant ID`, `Switch to order menu` (constant), name and address columns (mostly unique text)

## Evaluation metrics
MAE, MSE, RMSE (lower is better) and R² (higher is better). 5-fold cross-validation RMSE on the training data checks stability. A mean-only baseline gives a reference.

## Results (from an actual run)

| Model | MAE | MSE | RMSE | R² | CV RMSE |
|---|---|---|---|---|---|
| **Random Forest** | 0.2352 | 0.1026 | 0.3204 | 0.6682 | 0.3394 |
| Linear Regression | 0.2496 | 0.1132 | 0.3365 | 0.6340 | 0.3551 |
| Decision Tree | 0.2641 | 0.1290 | 0.3592 | 0.5828 | 0.3764 |
| Baseline (mean) | 0.4552 | 0.3093 | 0.5561 | -0.0001 | - |

Exact values can differ slightly with other library versions.

## Feature importance
Measured by permutation importance: how much test R² drops when a column is shuffled.

1. **Votes** (0.573) is by far the strongest signal.
2. **Cuisines** (0.090).
3. **Latitude** (0.058) and **Longitude** (0.046), meaning location.
4. **Currency** (0.026) and **Average Cost for two** (0.025).

These show what the model relies on, not what causes a good rating. Popular restaurants collect more votes, and good ratings may also attract votes. Related columns (city, coordinates, country, currency) share information, so each can look less important on its own.

## Installation
```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## How to run
```bash
python main.py                  # full pipeline (run this first)
python src/prediction.py        # predict the built-in example
python src/prediction.py my.json
jupyter notebook notebooks/Restaurant_Rating_Analysis.ipynb
```

Example `my.json`:
```json
{"Country Code": 1, "City": "New Delhi", "Currency": "Indian Rupees(Rs.)",
 "Cuisines": "North Indian, Chinese", "Average Cost for two": 800,
 "Price range": 2, "Votes": 150, "Has Table booking": "No",
 "Has Online delivery": "Yes"}
```
`Longitude`, `Latitude` and `Is delivering now` are optional.

Load `.pkl` files only from sources you trust. If loading fails after a library change, run `python main.py` again.

## Limitations
- The model needs a vote count, so it does not suit a brand-new restaurant with no votes.
- The data is mostly from India, so predictions elsewhere are less reliable.
- Very high and very low ratings tend to be pulled towards the average.
- The best model was chosen on the test set, so its test score may be slightly optimistic.

## Conclusion
Random Forest performed best, explaining about 67% of the variation in ratings with a typical absolute error of about 0.24 points.
