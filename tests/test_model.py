import json
import math
from pathlib import Path

import pytest

from model import FEATURES, JsonSurvivalModel


def test_safe_json_predictor_uses_versioned_sex_mapping(model_path):
    predictor = JsonSurvivalModel.load(model_path)

    female = predictor.probability([1, 0, 28, 0, 0, 40, 1])
    male = predictor.probability([1, 1, 28, 0, 0, 40, 1])

    assert female == pytest.approx(1 / (1 + math.exp(-1)))
    assert male == pytest.approx(0.5)


@pytest.mark.parametrize("field,value", [
    ("format", "unknown"), ("features", list(reversed(FEATURES))),
    ("sex_codes", {"female": 1, "male": 0}), ("scales", [0] * 7),
    ("coefficients", [float("inf")] * 7), ("intercept", True),
    ("intercept", 10 ** 500),
    ("provenance", {}),
])
def test_incompatible_or_unprovenanced_artifact_is_rejected(model_path, field, value):
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    artifact[field] = value
    model_path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="artifact"):
        JsonSurvivalModel.load(model_path)


def test_missing_model_fails_explicitly_instead_of_synthetic_predictions(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_model.py"):
        JsonSurvivalModel.load(tmp_path / "absent.json")


def test_pickle_bytes_are_rejected_as_data_not_deserialized(tmp_path):
    artifact = tmp_path / "untrusted.pkl"
    artifact.write_bytes(b"not JSON; must not be executed")

    with pytest.raises(ValueError, match="artifact"):
        JsonSurvivalModel.load(artifact)


@pytest.mark.parametrize("row", [[1], [1, 0, float("nan"), 0, 0, 40, 1]])
def test_invalid_feature_vector_is_rejected(model_path, row):
    with pytest.raises(ValueError, match="features"):
        JsonSurvivalModel.load(model_path).probability(row)


@pytest.mark.parametrize("score,expected", [(1e9, 1.0), (-1e9, 0.0)])
def test_extreme_finite_scores_do_not_overflow(model_path, score, expected):
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    artifact["intercept"] = score
    model_path.write_text(json.dumps(artifact), encoding="utf-8")

    assert JsonSurvivalModel.load(model_path).probability([1, 0, 28, 0, 0, 40, 1]) == expected


@pytest.mark.parametrize("size", [999_999, 1_000_000, 1_000_001])
def test_model_file_byte_limit_includes_boundary_and_rejects_one_extra_byte(model_path, size):
    contents = model_path.read_bytes()
    model_path.write_bytes(contents + b" " * (size - len(contents)))

    if size > 1_000_000:
        with pytest.raises(ValueError, match="exceeds 1 MB"):
            JsonSurvivalModel.load(model_path)
    else:
        assert JsonSurvivalModel.load(model_path).probability([1, 0, 28, 0, 0, 40, 1]) > 0.5


def test_model_growth_at_open_cannot_bypass_actual_read_limit(model_path, monkeypatch):
    contents = model_path.read_bytes()
    oversized = contents + b" " * (1_000_001 - len(contents))
    original_open = Path.open
    modes = []

    def grow_before_open(path, mode="r", *args, **kwargs):
        if path == model_path:
            modes.append(mode)
            with original_open(path, "wb") as stream:
                stream.write(oversized)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", grow_before_open)

    with pytest.raises(ValueError, match="exceeds 1 MB"):
        JsonSurvivalModel.load(model_path)

    assert modes == ["rb"]


def test_model_loader_uses_one_binary_handle_with_a_bounded_read(model_path, monkeypatch):
    original_open = Path.open
    modes, reads = [], []

    class BoundedReader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def read(self, size=-1):
            reads.append(size)
            assert size == 1_000_001, "artifact reads must stop at limit plus one byte"
            return self.stream.read(size)

    def track_open(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        if path == model_path:
            modes.append(mode)
            return BoundedReader(stream)
        return stream

    monkeypatch.setattr(Path, "open", track_open)

    predictor = JsonSurvivalModel.load(model_path)

    assert predictor.probability([1, 0, 28, 0, 0, 40, 1]) > 0.5
    assert modes == ["rb"]
    assert reads == [1_000_001]
