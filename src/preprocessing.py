import numpy as np
import pandas as pd
import os

DATA_PATH = os.getenv("DATA_PATH", "data/transaction-dataset.csv")
FEATURES = ["title_key", "merchant_pan_entry_method", "amount_log"]
TARGET = "minor_category"
MINOR_TO_MAJOR = {
    "atm": "finance",
    "betting": "entertainment",
    "hairdresser": "self_care",
    "multimedia": "entertainment",
    "others_shopping": "shopping",
    "pharmacies": "self_care",
    "refund": None,
    "restaurants": "restaurants_bars_cafes",
    "supermarkets": "groceries",
    "tolls_gas_stations": "transportation",
    "transport_means": "transportation",
    "travel_means": "travel",
}


def normalize_title(title: pd.Series) -> pd.Series:
    return (
        title.str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", "ignore")
        .str.decode("ascii")
        .str.replace(r"[^a-z0-9]+", "", regex=True)
    )


def is_refund(transactions: pd.DataFrame) -> pd.Series:
    return transactions["amount_value"] > 0


def prepare_features(transactions: pd.DataFrame) -> pd.DataFrame:
    return transactions.assign(
        title_key=normalize_title(transactions["title"]),
        amount_log=np.log1p(transactions["amount_value"].abs()),
    )[FEATURES]


def load_training_data(path: str = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    transactions = pd.read_csv(path)
    transactions = transactions.drop_duplicates(subset=transactions.columns.drop("transaction_id"))
    transactions = transactions[~is_refund(transactions)]
    return prepare_features(transactions), transactions[TARGET]
