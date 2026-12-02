import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from model import JsonSurvivalModel
from train_model import build_model
import train_model
from web import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_explicit_rebuild_is_deterministic_and_tracks_input_not_historical_pickle(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    dataset = ROOT / "titanic.csv"

    for output in (first, second):
        build_model(dataset, output, source="Bundled CSV; original provenance unverified",
                    license_note="Unverified; local educational verification only")

    artifact = json.loads(first.read_text(encoding="utf-8"))
    assert first.read_bytes() == second.read_bytes()
    assert artifact["provenance"]["sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert artifact["provenance"]["training_rows"] == 712
    assert artifact["provenance"]["heldout_rows"] == 179
    assert 0 <= JsonSurvivalModel.load(first).probability([1, 0, 28, 0, 0, 40, 1]) <= 1


@pytest.mark.parametrize("source,license_note", [("", "test"), ("test", " ")])
def test_training_requires_explicit_provenance_statement(tmp_path, source, license_note):
    with pytest.raises(ValueError, match="provenance"):
        build_model(ROOT / "titanic.csv", tmp_path / "model.json", source=source, license_note=license_note)


@pytest.mark.parametrize("column,value", [("Sex", "unknown"), ("Survived", 3), ("Pclass", 9), ("Fare", -1)])
def test_training_rejects_invalid_categories_targets_and_measurements(tmp_path, column, value):
    data = pd.read_csv(ROOT / "titanic.csv")
    data.loc[0, column] = value
    path = tmp_path / "invalid.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="training data"):
        build_model(path, tmp_path / "model.json", source="test", license_note="test")


def test_exported_json_matches_fresh_sklearn_pipeline_probabilities(tmp_path, monkeypatch):
    captured = []
    make_pipeline = train_model.make_pipeline

    def capture_pipeline(*steps):
        pipeline = make_pipeline(*steps)
        captured.append(pipeline)
        return pipeline

    monkeypatch.setattr(train_model, "make_pipeline", capture_pipeline)
    path = tmp_path / "model.json"
    build_model(ROOT / "titanic.csv", path, source="test; provenance unverified", license_note="test only")
    features = [1, 0, 28.5, 0, 0, 40.25, 1]
    frame = pd.DataFrame([features], columns=["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"])

    exported_probability = JsonSurvivalModel.load(path).probability(features)

    assert exported_probability == pytest.approx(captured[0].predict_proba(frame)[0, 1], abs=1e-12)


def test_builder_refuses_to_overwrite_training_data(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("training data must remain unchanged", encoding="utf-8")

    with pytest.raises(ValueError, match="overwrite"):
        build_model(path, path, source="test", license_note="test")

    assert path.read_text(encoding="utf-8") == "training data must remain unchanged"


def test_provenance_hash_describes_exact_bytes_used_even_if_source_changes(tmp_path, monkeypatch):
    original = (ROOT / "titanic.csv").read_bytes()
    source = tmp_path / "source.csv"
    source.write_bytes(original)
    make_pipeline = train_model.make_pipeline

    def change_source_after_reading(*steps):
        source.write_bytes(original + b"\n")
        return make_pipeline(*steps)

    monkeypatch.setattr(train_model, "make_pipeline", change_source_after_reading)
    output = tmp_path / "model.json"

    build_model(source, output, source="local test", license_note="test only")

    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["provenance"]["sha256"] == hashlib.sha256(original).hexdigest()


def test_rejected_fit_preserves_previous_model_bytes_loadability_and_app_startup(tmp_path, model_path):
    rows = [dict(Pclass=i % 3 + 1, Sex=["female", "male"][i % 2],
                 Age=i * 1e-14, SibSp=0, Parch=0, Fare=20,
                 Embarked="S", Survived=i % 2) for i in range(20)]
    data_path = tmp_path / "tiny-ages.csv"
    pd.DataFrame(rows).to_csv(data_path, index=False)
    before = model_path.read_bytes()
    features = [1, 0, 28, 0, 0, 40, 1]
    probability = JsonSurvivalModel.load(model_path).probability(features)
    app = create_app({"MODEL_PATH": str(model_path), "DATABASE": str(tmp_path / "before.db"),
                      "DASHBOARD_URL": "", "TESTING": True})
    assert app.test_client().get("/").status_code == 200
    before_files = set(tmp_path.iterdir())

    with pytest.raises(ValueError, match="positive scales"):
        build_model(data_path, model_path, source="Synthetic boundary fixture", license_note="Test only")

    assert model_path.read_bytes() == before
    assert set(tmp_path.iterdir()) == before_files
    assert JsonSurvivalModel.load(model_path).probability(features) == probability
    restarted = create_app({"MODEL_PATH": str(model_path), "DATABASE": str(tmp_path / "after.db"),
                            "DASHBOARD_URL": "", "TESTING": True})
    assert restarted.test_client().get("/").status_code == 200


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_model_publication_io_failure_preserves_previous_artifact_and_cleans_temporary(
        tmp_path, model_path, monkeypatch, failure):
    before = model_path.read_bytes()
    before_files = set(tmp_path.iterdir())

    if failure == "write":
        def fail_write(artifact, stream, **options):
            stream.write('{"incomplete":')
            raise OSError("simulated partial model write failure")

        monkeypatch.setattr(train_model.json, "dump", fail_write)
    else:
        def fail_replace(path, target):
            assert path != model_path and path.parent == model_path.parent
            assert target == model_path
            JsonSurvivalModel.load(path)
            assert model_path.read_bytes() == before
            raise OSError("simulated atomic model replacement failure")

        monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated"):
        build_model(ROOT / "titanic.csv", model_path, source="Local test", license_note="Test only")

    assert model_path.read_bytes() == before
    assert set(tmp_path.iterdir()) == before_files
    assert JsonSurvivalModel.load(model_path).probability([1, 0, 28, 0, 0, 40, 1]) > 0.5


def test_successful_build_validates_sibling_before_replacing_existing_model(tmp_path, model_path, monkeypatch):
    before = model_path.read_bytes()
    before_files = set(tmp_path.iterdir())
    original_load = JsonSurvivalModel.load
    validated = []

    def validate_candidate(cls, path):
        candidate = Path(path)
        assert candidate != model_path and candidate.parent == model_path.parent
        assert model_path.read_bytes() == before
        validated.append(candidate)
        return original_load(candidate)

    with monkeypatch.context() as patch:
        patch.setattr(JsonSurvivalModel, "load", classmethod(validate_candidate))

        output = build_model(ROOT / "titanic.csv", model_path, source="Local test", license_note="Test only")

    assert output == model_path
    assert len(validated) == 1
    assert model_path.read_bytes() != before
    assert set(tmp_path.iterdir()) == before_files
    assert 0 <= JsonSurvivalModel.load(model_path).probability([1, 0, 28, 0, 0, 40, 1]) <= 1
