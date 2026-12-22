import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.train import train

OBVIOUS_TRANSACTIONS = [
    ("MC DONALD'S", -9.5, "CHIP_CONTACTLESS", "restaurants"),
    ("RETRAIT DAB", -40.0, "CHIP", "atm"),
    ("NETFLIX.COM", -13.49, "CARD_ON_FILE", "multimedia"),
    ("PHARMACIE", -12.3, "CHIP_CONTACTLESS", "pharmacies"),
    ("LIDL", -35.2, "CHIP_CONTACTLESS", "supermarkets"),
    ("BETCLIC", -20.0, "MANUAL", "betting"),
    ("TOTAL", -60.0, "CHIP_CONTACTLESS", "tolls_gas_stations"),
    ("SNCF-VOYAGEURS", -45.0, "MANUAL", "travel_means"),
    ("SHOP COIFFURE", -25.0, "CHIP_CONTACTLESS", "hairdresser"),
    ("AMAZON EU SARL", -30.0, "CARD_ON_FILE", "others_shopping"),
    ("NETFLIX.COM", 13.49, "CARD_ON_FILE", "refund"),
]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_path = tmp_path_factory.mktemp("models") / "model.joblib"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.model.MODEL_PATH", model_path)
        patch.setattr("src.train.MODEL_PATH", model_path)
        train("logistic_regression")
        with TestClient(app) as client:
            yield client


def test_health_returns_trained_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_name"] == "logistic_regression"


@pytest.mark.parametrize("title, amount_value, entry_method, expected", OBVIOUS_TRANSACTIONS)
def test_predict_obvious_transactions(client, title, amount_value, entry_method, expected):
    response = client.post(
        "/predict",
        json={
            "title": title,
            "amount_value": amount_value,
            "merchant_pan_entry_method": entry_method,
        },
    )
    assert response.status_code == 200
    assert response.json()["minor_category"] == expected
