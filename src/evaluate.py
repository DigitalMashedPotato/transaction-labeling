from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

from src.model import MODELS, build_pipeline
from src.preprocessing import load_training_data

REPORTS_DIR = Path("reports")
SPLITS = {
    "grouped": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    "random": StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
}


def evaluate(model_name: str, split_name: str, features: pd.DataFrame, labels: pd.Series) -> float:
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    groups = features["title_key"] if split_name == "grouped" else None
    predictions = cross_val_predict(
        build_pipeline(model_name),
        features,
        encoded_labels,
        groups=groups,
        cv=SPLITS[split_name],
    )
    predicted_labels = encoder.inverse_transform(predictions)

    report = classification_report(labels, predicted_labels, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(REPORTS_DIR / f"{model_name}_{split_name}_report.csv")

    ConfusionMatrixDisplay.from_predictions(
        labels,
        predicted_labels,
        normalize="true",
        values_format=".2f",
        xticks_rotation=45,
        cmap="Blues",
    )
    plt.gcf().set_size_inches(10, 9)
    plt.savefig(
        REPORTS_DIR / f"{model_name}_{split_name}_confusion_matrix.png", bbox_inches="tight"
    )
    plt.close()

    return f1_score(labels, predicted_labels, average="macro")


if __name__ == "__main__":
    REPORTS_DIR.mkdir(exist_ok=True)
    features, labels = load_training_data()
    scores = pd.DataFrame(
        {
            split_name: {name: evaluate(name, split_name, features, labels) for name in MODELS}
            for split_name in SPLITS
        }
    )
    print(scores.round(3))
