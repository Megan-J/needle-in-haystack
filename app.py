"""Scoring API: POST a transaction to /score and get back a fraud score."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model
from xgboost import XGBClassifier


class _Strict(BaseModel):
    # Reject unknown fields, and NaN or infinity.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# One required number for each of V1..V28, plus a non-negative Amount.
Transaction = create_model(
    "Transaction",
    __base__=_Strict,
    **{f"V{i}": (float, ...) for i in range(1, 29)},
    Amount=(float, Field(..., ge=0)),
)


class Score(BaseModel):
    score: float
    is_fraud: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, not on every request."""
    model_dir = Path(os.environ.get("MODEL_DIR", "model"))
    metadata = json.loads((model_dir / "metadata.json").read_text())
    model = XGBClassifier()
    model.load_model(model_dir / "model.json")
    app.state.model = model
    app.state.threshold = metadata["threshold"]
    app.state.features = metadata["features"]
    yield


app = FastAPI(title="needle-in-haystack", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Leave the rejected value out of the reply: NaN and infinity can't be written as JSON.
    errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=Score)
def score(transaction: Transaction, request: Request):
    state = request.app.state
    # Put the columns in the order the model was trained with.
    row = pd.DataFrame([transaction.model_dump()])[state.features]
    probability = float(state.model.predict_proba(row)[0, 1])
    return Score(score=probability, is_fraud=probability >= state.threshold)
