import sqlite3
import threading

import pytest

from web import create_app


@pytest.mark.parametrize("path", ["/", "/about", "/Team", "/result"])
def test_clean_clone_renders_real_templates(app, path):
    response = app.test_client().get(path)

    assert response.status_code == 200
    assert b"Titanic" in response.data


@pytest.mark.parametrize("code,label", [(0, "Female"), (1, "Male")])
def test_history_gender_agrees_with_notebook_encoding(app, monkeypatch, code, label):
    with sqlite3.connect(app.config["DATABASE"]) as connection:
        connection.execute(
            "INSERT INTO predictions (pclass,gender,age,sibsp,parch,fare,embarked,prediction,Probability) "
            "VALUES (1,?,28,0,0,40,1,?,0.75)",
            (code, b"\x01"),
        )
    # Isolate the history contract from the separately tested missing templates.
    view_globals = app.view_functions["result"].__globals__
    monkeypatch.setitem(view_globals, "render_template", lambda template, **kw: repr(kw))

    response = app.test_client().get("/result")

    assert label in response.get_data(as_text=True)


def test_dashboard_visits_only_redirect_to_configured_origin(app, monkeypatch):
    def forbid_server_start(_):
        pytest.fail("a dashboard visit must not start a service/thread")

    monkeypatch.setattr(threading.Thread, "start", forbid_server_start)

    responses = [app.test_client().get("/dashboard") for _ in range(3)]

    assert [response.status_code for response in responses] == [302] * 3
    assert {response.location for response in responses} == {
        "https://dashboard.example.test/titanic/"
    }


@pytest.mark.parametrize("code,label", [("0", "Female"), ("1", "Male")])
def test_form_prediction_persistence_and_real_history_share_encoding(app, passenger, code, label):
    passenger["Gender"] = code
    passenger["Age"] = "28.5"
    passenger["Fare"] = "40.25"

    response = app.test_client().post("/predict", data=passenger, follow_redirects=True)

    assert response.status_code == 200
    assert label in response.get_data(as_text=True)
    with sqlite3.connect(app.config["DATABASE"]) as connection:
        row = connection.execute("SELECT gender, age, fare, prediction FROM predictions").fetchone()
    assert row == (int(code), 28.5, 40.25, 1)


@pytest.mark.parametrize("field,value", [
    ("Gender", "2"), ("Age", "-1"), ("Age", "nan"), ("Fare", "inf"),
    ("Pclass", "F"), ("SibSp", "1.5"), ("Embarked", "9"),
])
def test_invalid_form_is_400_without_persisting_prediction(app, passenger, field, value):
    passenger[field] = value

    response = app.test_client().post("/predict", data=passenger)

    assert response.status_code == 400
    with sqlite3.connect(app.config["DATABASE"]) as connection:
        assert connection.execute("SELECT count(*) FROM predictions").fetchone()[0] == 0


def test_missing_form_fields_are_400(app):
    response = app.test_client().post("/predict", data={})

    assert response.status_code == 400


@pytest.mark.parametrize("field", ["Pclass", "Gender", "SibSp", "Parch", "Embarked"])
def test_oversized_integer_is_400_without_overflow_or_persisting(app, passenger, field):
    passenger[field] = "9" * 1_000

    response = app.test_client().post("/predict", data=passenger)

    assert response.status_code == 400
    with sqlite3.connect(app.config["DATABASE"]) as connection:
        assert connection.execute("SELECT count(*) FROM predictions").fetchone()[0] == 0


def test_lowercase_team_route_is_available(app):
    assert app.test_client().get("/team").status_code == 200


def test_dashboard_without_config_renders_setup_not_localhost_redirect(app):
    app.config["DASHBOARD_URL"] = ""

    response = app.test_client().get("/dashboard")

    assert response.status_code == 200
    assert b"TITANIC_DASHBOARD_URL" in response.data
    assert response.location is None


def test_result_uses_saved_prediction_not_tamperable_query_values(app, passenger):
    client = app.test_client()
    client.post("/predict", data=passenger)

    response = client.get("/result?prediction=0&Probability=0")

    assert response.status_code == 200
    assert b"73.1%" in response.data


def test_result_handles_integer_and_historical_numpy_blob_predictions(app):
    with sqlite3.connect(app.config["DATABASE"]) as connection:
        connection.executemany(
            "INSERT INTO predictions (pclass,gender,age,sibsp,parch,fare,embarked,prediction,Probability) "
            "VALUES (1,0,28,0,0,40,1,?,0.75)",
            [(0,), ((1).to_bytes(8, byteorder="little"),)],
        )

    response = app.test_client().get("/result")

    assert response.status_code == 200
    assert b"Not survived" in response.data
    assert b"Survived" in response.data


@pytest.mark.parametrize("url", ["javascript:alert(1)", "//remote.example", "https://user:secret@example.test",
                               "http://example.test:invalid", "https://example.test/ with spaces"])
def test_invalid_dashboard_configuration_fails_at_startup(model_path, tmp_path, url):
    with pytest.raises(ValueError, match="DASHBOARD_URL"):
        create_app({"MODEL_PATH": str(model_path), "DATABASE": str(tmp_path / "db"), "DASHBOARD_URL": url})


def test_missing_model_prevents_startup_and_database_creation(tmp_path):
    database = tmp_path / "must-not-be-created.db"

    with pytest.raises(FileNotFoundError, match="train_model.py"):
        create_app({"MODEL_PATH": str(tmp_path / "missing.json"), "DATABASE": str(database)})

    assert not database.exists()


def test_oversized_prediction_request_is_rejected(app):
    response = app.test_client().post("/predict", data={"Age": "1" * 20_000})

    assert response.status_code == 413


@pytest.mark.parametrize("later_submissions", [1, 6])
def test_interleaved_submissions_display_their_own_saved_result(app, passenger, later_submissions):
    client = app.test_client()
    first = client.post("/predict", data=passenger)
    passenger["Gender"] = "1"
    for _ in range(later_submissions):
        client.post("/predict", data=passenger)

    response = client.get(first.location)

    saved_result = response.get_data(as_text=True).split('<section class="notice"')[1].split("</section>")[0]
    assert "73.1%" in saved_result
    assert "50.0%" not in saved_result


@pytest.mark.parametrize("query,status", [("id=abc", 400), ("id=-1", 400), ("id=999", 404),
                                        ("id=999999999999999999999999999999", 400)])
def test_invalid_or_absent_saved_result_id_has_explicit_error(app, query, status):
    assert app.test_client().get("/result?" + query).status_code == status
