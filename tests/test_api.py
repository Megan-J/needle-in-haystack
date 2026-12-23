"""API tests. They use the saved model in model/, so they don't need the dataset."""

import json

import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture(scope="module")
def client():
    # The "with" block runs the startup code that loads the model.
    with TestClient(app) as test_client:
        yield test_client


def transaction(**changes):
    """A valid request body, with any fields overridden."""
    body = {f"V{i}": 0.0 for i in range(1, 29)}
    body["Amount"] = 25.0
    body.update(changes)
    return body


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_transaction_gets_a_score(client):
    response = client.post("/score", json=transaction())
    assert response.status_code == 200
    assert 0 <= response.json()["score"] <= 1


def test_zero_amount_is_allowed(client):
    assert client.post("/score", json=transaction(Amount=0)).status_code == 200


@pytest.mark.parametrize("threshold, expected", [(0.0, True), (1.1, False)])
def test_is_fraud_follows_the_threshold(client, threshold, expected):
    original = app.state.threshold
    app.state.threshold = threshold
    try:
        assert client.post("/score", json=transaction()).json()["is_fraud"] is expected
    finally:
        app.state.threshold = original


@pytest.mark.parametrize(
    "changes",
    [{"Amount": -1}, {"Amount": "abc"}, {"V1": None}, {"Amont": 5}],
    ids=["negative amount", "not a number", "null value", "unknown field"],
)
def test_bad_values_are_rejected(client, changes):
    assert client.post("/score", json=transaction(**changes)).status_code == 422


def test_missing_field_is_rejected(client):
    body = transaction()
    del body["V5"]
    assert client.post("/score", json=body).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_non_finite_numbers_are_rejected(client, value):
    # NaN and Infinity aren't standard JSON, so build the text by hand.
    text = json.dumps(transaction(V1="PLACEHOLDER")).replace('"PLACEHOLDER"', value)
    response = client.post("/score", content=text, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
