"""Explicit, reproducible CSV-to-JSON build. Never reads the historical pickle."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import EMBARKED_CODES, FEATURES, MODEL_FORMAT, SEX_CODES, JsonSurvivalModel


def _validate_numeric_features(frame: pd.DataFrame) -> None:
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Invalid training data: infinite measurements")
    domains = {"Pclass": (1, 3), "Age": (0, 120), "Fare": (0, 100_000),
               "SibSp": (0, 20), "Parch": (0, 20)}
    for column, (minimum, maximum) in domains.items():
        values = frame[column].dropna()
        if not values.between(minimum, maximum).all():
            raise ValueError(f"Invalid training data: {column} outside supported domain")
        if column in ("Pclass", "SibSp", "Parch") and not values.mod(1).eq(0).all():
            raise ValueError(f"Invalid training data: {column} must be integral")
    if frame[list(FEATURES)].isna().all().any():
        raise ValueError("Invalid training data: entirely missing feature")


def _training_frame(contents: bytes) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(contents))
    required = set(FEATURES) | {"Survived"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Invalid training data: missing columns {sorted(required - set(frame.columns))}")
    frame = frame[[*FEATURES, "Survived"]].copy()
    if not frame["Sex"].isin(SEX_CODES).all() or not frame["Embarked"].dropna().isin(EMBARKED_CODES).all():
        raise ValueError("Invalid training data: unknown Sex or Embarked category")
    frame["Sex"] = frame["Sex"].map(SEX_CODES)
    frame["Embarked"] = frame["Embarked"].map(EMBARKED_CODES)
    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid training data: features and target must be numeric") from error
    _validate_numeric_features(frame)
    if frame["Pclass"].isna().any() or not frame["Survived"].isin([0, 1]).all():
        raise ValueError("Invalid training data: required class/outcome missing or unknown")
    counts = frame["Survived"].value_counts()
    if len(frame) < 10 or len(counts) != 2 or counts.min() < 2:
        raise ValueError("Invalid training data: need at least ten rows and both survival classes")
    return frame


def build_model(data_path: str | Path, output_path: str | Path, *, source: str, license_note: str) -> Path:
    """Fit training-only preprocessing/model and export JSON with operator provenance."""
    if not source.strip() or not license_note.strip():
        raise ValueError("Explicit source and license provenance statements are required")
    data_path, output_path = Path(data_path), Path(output_path)
    if data_path.resolve() == output_path.resolve():
        raise ValueError("Model output must not overwrite training data")
    contents = data_path.read_bytes()
    frame = _training_frame(contents)
    train, heldout = train_test_split(frame, test_size=0.2, random_state=42, stratify=frame["Survived"])
    if train[list(FEATURES)].isna().all().any():
        raise ValueError("Invalid training data: training partition has an entirely missing feature")
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, random_state=42))
    pipeline.fit(train[list(FEATURES)], train["Survived"])
    imputer, scaler, estimator = pipeline.steps[0][1], pipeline.steps[1][1], pipeline.steps[2][1]
    artifact = {
        "format": MODEL_FORMAT, "features": list(FEATURES),
        "sex_codes": SEX_CODES, "embarked_codes": EMBARKED_CODES,
        "means": scaler.mean_.tolist(), "scales": scaler.scale_.tolist(),
        "coefficients": estimator.coef_[0].tolist(), "intercept": float(estimator.intercept_[0]),
        "provenance": {"source": source.strip(), "license": license_note.strip(),
                       "sha256": hashlib.sha256(contents).hexdigest(),
                       "training_rows": len(train), "heldout_rows": len(heldout), "seed": 42,
                       "sklearn_version": sklearn.__version__,
                       "training_imputation_medians": imputer.statistics_.tolist()},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent,
                                prefix=f".{output_path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(artifact, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        JsonSurvivalModel.load(temporary_path)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return output_path


def main() -> None:
    """Build only when explicitly invoked; invalid data/configuration returns a CLI error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("instance/model.json"))
    parser.add_argument("--source", required=True, help="Actual data source/version or explicit provenance uncertainty")
    parser.add_argument("--license-note", required=True, help="Applicable terms or explicit unresolved local-use limitation")
    arguments = parser.parse_args()
    try:
        path = build_model(arguments.data, arguments.output, source=arguments.source, license_note=arguments.license_note)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Model build failed: {error}\n")
    print(f"Built {path}; no performance or historical-pickle compatibility claim. Review provenance before deployment.")


if __name__ == "__main__":
    main()
