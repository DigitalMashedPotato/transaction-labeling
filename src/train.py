import sys
from datetime import datetime, timezone

import joblib
from sklearn.preprocessing import LabelEncoder

from src.model import MODEL_PATH, build_pipeline
from src.preprocessing import load_training_data


def train(model_name: str) -> None:
    features, labels = load_training_data()
    encoder = LabelEncoder()
    pipeline = build_pipeline(model_name)
    pipeline.fit(features, encoder.fit_transform(labels))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "label_encoder": encoder,
            "model_name": model_name,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        MODEL_PATH,
    )


if __name__ == "__main__":
    train(sys.argv[1])
