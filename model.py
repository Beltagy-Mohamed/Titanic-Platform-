"""Versioned feature contract and non-executable JSON inference adapter."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

FEATURES = ("Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked")
SEX_CODES = {"female": 0, "male": 1}
SEX_LABELS = {code: name.title() for name, code in SEX_CODES.items()}
EMBARKED_CODES = {"Q": 0, "S": 1, "C": 2}
EMBARKED_LABELS = {0: "Queenstown", 1: "Southampton", 2: "Cherbourg"}
CLASS_LABELS = {1: "First Class", 2: "Second Class", 3: "Third Class"}
MODEL_FORMAT = "titanic-logistic-v1"
MAX_MODEL_BYTES = 1_000_000


def _number(value: object) -> bool:
    return type(value) in (int, float) and abs(value) <= 1e9 and math.isfinite(value)


def _vector(artifact: dict, key: str) -> tuple[float, ...]:
    values = artifact.get(key)
    if not isinstance(values, list) or len(values) != len(FEATURES) or not all(map(_number, values)):
        raise ValueError(f"Invalid model artifact: {key} must have seven finite numeric values")
    return tuple(float(value) for value in values)


def _validate_provenance(provenance: object) -> None:
    if not isinstance(provenance, dict):
        raise ValueError("Invalid model artifact: provenance is required")
    for key in ("source", "license"):
        if not isinstance(provenance.get(key), str) or not provenance[key].strip():
            raise ValueError(f"Invalid model artifact: provenance.{key} is required")
    if not re.fullmatch(r"[0-9a-f]{64}", str(provenance.get("sha256", ""))):
        raise ValueError("Invalid model artifact: provenance.sha256 is required")
    count = provenance.get("training_rows")
    if type(count) is not int or count < 1:
        raise ValueError("Invalid model artifact: positive training_rows is required")


def _validate_manifest(artifact: object) -> dict:
    if not isinstance(artifact, dict):
        raise ValueError("Invalid model artifact: expected a JSON object")
    contract = {"format": MODEL_FORMAT, "features": list(FEATURES),
                "sex_codes": SEX_CODES, "embarked_codes": EMBARKED_CODES}
    if any(artifact.get(key) != value for key, value in contract.items()):
        raise ValueError("Incompatible model artifact: format, features or category encodings differ")
    _validate_provenance(artifact.get("provenance"))
    return artifact


@dataclass(frozen=True)
class JsonSurvivalModel:
    """Immutable logistic parameters; no Python object deserialization or fallback."""

    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    @classmethod
    def load(cls, path: str | Path) -> "JsonSurvivalModel":
        """Load a compatible JSON manifest, rejecting missing/invalid model data."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}. Build it explicitly with train_model.py; see README.md")
        with path.open("rb") as stream:
            contents = stream.read(MAX_MODEL_BYTES + 1)
        if len(contents) > MAX_MODEL_BYTES:
            raise ValueError("Invalid model artifact: file exceeds 1 MB")
        try:
            artifact = _validate_manifest(json.loads(contents.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Invalid model artifact: expected UTF-8 JSON, never pickle") from error
        means, scales = _vector(artifact, "means"), _vector(artifact, "scales")
        coefficients = _vector(artifact, "coefficients")
        intercept = artifact.get("intercept")
        if any(value < 1e-12 for value in scales) or not _number(intercept):
            raise ValueError("Invalid model artifact: positive scales and finite intercept required")
        return cls(means, scales, coefficients, float(intercept))

    def probability(self, features: Sequence[float]) -> float:
        """Return P(survived=1) for seven finite ordered features; reject bad input."""
        if len(features) != len(FEATURES) or not all(map(_number, features)):
            raise ValueError("Model features must contain seven finite numeric values")
        score = self.intercept + math.fsum(
            coefficient * (value - mean) / scale
            for value, mean, scale, coefficient in zip(features, self.means, self.scales, self.coefficients)
        )
        if score >= 0:
            return 1 / (1 + math.exp(-score))
        exponential = math.exp(score)
        return exponential / (1 + exponential)
