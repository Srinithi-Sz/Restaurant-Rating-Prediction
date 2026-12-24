"""Model definitions, training and saving."""
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data_preprocessing import MODEL_PATH, RANDOM_STATE, build_preprocessor


def get_models():
    """Return one full pipeline (preprocessing + model) per algorithm."""
    models = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (DecisionTreeRegressor(
            max_depth=10, min_samples_leaf=10, random_state=RANDOM_STATE), False),
        "Random Forest": (RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, max_features=0.33,
            random_state=RANDOM_STATE, n_jobs=-1), False),
    }
    return {name: Pipeline([("preprocessor", build_preprocessor(scale)), ("model", model)])
            for name, (model, scale) in models.items()}


def train_models(X_train, y_train):
    """Fit every pipeline on the training data."""
    return {name: pipe.fit(X_train, y_train) for name, pipe in get_models().items()}


def save_model(pipeline, path=MODEL_PATH):
    """Save the preprocessing and model together in one file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path, compress=3)
