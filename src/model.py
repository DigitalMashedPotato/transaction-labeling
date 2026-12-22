from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import os

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "xgboost": XGBClassifier(random_state=42),
}


def build_pipeline(model_name: str) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("title", TfidfVectorizer(analyzer="char", ngram_range=(2, 3)), "title_key"),
            ("entry_method", OneHotEncoder(handle_unknown="ignore"), ["merchant_pan_entry_method"]),
            ("amount", StandardScaler(), ["amount_log"]),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", clone(MODELS[model_name]))])


def load_model() -> dict:
    return joblib.load(MODEL_PATH)
