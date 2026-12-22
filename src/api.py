from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.model import load_model
from src.preprocessing import MINOR_TO_MAJOR, is_refund, prepare_features

model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.update(load_model())
    yield


app = FastAPI(lifespan=lifespan)


class Transaction(BaseModel):
    title: str
    amount_value: float
    merchant_pan_entry_method: str


class Prediction(BaseModel):
    minor_category: str
    major_category: str | None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_name": model["model_name"], "trained_at": model["trained_at"]}


@app.post("/predict")
def predict(transaction: Transaction) -> Prediction:
    transactions = pd.DataFrame([transaction.model_dump()])
    if is_refund(transactions).iloc[0]:
        minor_category = "refund"
    else:
        encoded_category = model["pipeline"].predict(prepare_features(transactions))
        minor_category = model["label_encoder"].inverse_transform(encoded_category)[0]
    return Prediction(minor_category=minor_category, major_category=MINOR_TO_MAJOR[minor_category])
