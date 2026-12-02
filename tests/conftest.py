"""Deterministic fixtures; historical pickle contents are never deserialized."""

import json

import pytest

from web import create_app


@pytest.fixture
def model_path(tmp_path):
    artifact = {
        "format": "titanic-logistic-v1",
        "features": ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"],
        "sex_codes": {"female": 0, "male": 1},
        "embarked_codes": {"Q": 0, "S": 1, "C": 2},
        "means": [0.0] * 7,
        "scales": [1.0] * 7,
        "coefficients": [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "intercept": 1.0,
        "provenance": {
            "source": "Synthetic test coefficients, not a trained passenger model",
            "license": "Test fixture only",
            "sha256": "0" * 64,
            "training_rows": 2,
            "seed": 42,
        },
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


@pytest.fixture
def app(tmp_path, model_path):
    return create_app({
        "TESTING": True,
        "DATABASE": str(tmp_path / "predictions.db"),
        "MODEL_PATH": str(model_path),
        "DASHBOARD_URL": "https://dashboard.example.test/titanic/",
    })


@pytest.fixture
def passenger():
    return {"Pclass": "1", "Gender": "0", "Age": "28", "SibSp": "0",
            "Parch": "0", "Fare": "40", "Embarked": "1"}
