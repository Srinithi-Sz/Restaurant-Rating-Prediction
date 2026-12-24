"""Loading, cleaning, splitting and encoding of the restaurant data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "Dataset.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = OUTPUT_DIR / "visualizations"

TARGET = "Aggregate rating"
RANDOM_STATE = 42

# Heavily skewed numbers get a log transform; the rest are used as they are.
SKEWED_FEATURES = ["Average Cost for two", "Votes"]
NUMERIC_FEATURES = ["Longitude", "Latitude", "Price range", "Cuisine count"]
CATEGORICAL_FEATURES = [
    "Country Code", "City", "Currency", "Has Table booking",
    "Has Online delivery", "Is delivering now",
]
TEXT_FEATURE = "Cuisines"
FEATURES = SKEWED_FEATURES + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TEXT_FEATURE]


def load_data(path=DATA_PATH):
    """Read the CSV file and check that the required columns exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    needed = (set(FEATURES) - {"Cuisine count"}) | {TARGET}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df


def inspect_data(df):
    """Summarise shape, types, missing values, duplicates and zero ratings."""
    zero = df[df[TARGET] == 0]
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["Restaurant ID"].duplicated().sum()),
        "zero_ratings": len(zero),
        "zero_rating_texts": zero["Rating text"].value_counts().to_dict(),
        "zero_rating_max_votes": int(zero["Votes"].max()) if len(zero) else 0,
    }


def add_features(df):
    """Fill missing cuisines and count the cuisines of each restaurant."""
    df = df.copy()
    cuisines = df[TEXT_FEATURE].fillna("").astype(str).str.strip()
    df[TEXT_FEATURE] = cuisines.replace("", "Unknown")
    df["Cuisine count"] = df[TEXT_FEATURE].str.split(",").str.len()
    return df


def clean_data(df):
    """Drop duplicates and unrated restaurants. Returns (data, number unrated)."""
    df = add_features(df.drop_duplicates())
    rated = df[df[TARGET] > 0].reset_index(drop=True)
    return rated, len(df) - len(rated)


def split_data(df):
    """80/20 split. Only the columns in FEATURES reach the model (no leakage)."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=RANDOM_STATE
    )


def build_preprocessor(scale=False):
    """Encoding pipeline. It is fitted on training data only."""
    skewed = [("impute", SimpleImputer(strategy="median")),
              ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        skewed.append(("scale", StandardScaler()))
        numeric.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=10)),
    ])
    # One 0/1 column per cuisine that appears in at least 10 training rows.
    cuisines = CountVectorizer(token_pattern=r"[^,\s][^,]*", binary=True, min_df=10)
    return ColumnTransformer([
        ("skewed", Pipeline(skewed), SKEWED_FEATURES),
        ("numeric", Pipeline(numeric), NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("cuisine", cuisines, TEXT_FEATURE),
    ])
