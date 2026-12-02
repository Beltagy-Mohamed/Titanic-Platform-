"""Flask application factory; services are launched by the operator, not routes."""

import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, current_app, redirect, render_template, request, url_for
from flask.typing import ResponseReturnValue

from model import CLASS_LABELS, EMBARKED_LABELS, SEX_LABELS, JsonSurvivalModel

ROOT = Path(__file__).resolve().parent


def _local_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _validate_dashboard_url(value: str) -> None:
    if not value:
        return
    try:
        parsed = urlsplit(value)
        parsed.port  # urlsplit defers invalid/range port validation until this property is read.
    except ValueError as error:
        raise ValueError("TITANIC_DASHBOARD_URL has an invalid host or port") from error
    if any((parsed.scheme not in ("http", "https"), not parsed.hostname,
            parsed.username, parsed.password, "\\" in value,
            any(character.isspace() for character in value))):
        raise ValueError("TITANIC_DASHBOARD_URL must be an absolute HTTP(S) URL without credentials")


def _initialize_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, pclass INTEGER, gender INTEGER,
                age REAL, sibsp INTEGER, parch INTEGER, fare REAL, embarked INTEGER,
                prediction INTEGER, Probability REAL
            )
        """)


def create_app(config: dict | None = None) -> Flask:
    """Initialize one app/model/database lifecycle; invalid configuration fails startup."""
    app = Flask(__name__, root_path=str(ROOT))
    app.config.from_mapping(
        MODEL_PATH=os.environ.get("TITANIC_MODEL_PATH", "instance/model.json"),
        DATABASE=os.environ.get("TITANIC_DATABASE", "instance/predictions.db"),
        DASHBOARD_URL=os.environ.get("TITANIC_DASHBOARD_URL", ""),
        MAX_CONTENT_LENGTH=16_384,
    )
    if config:
        app.config.update(config)
    _validate_dashboard_url(app.config["DASHBOARD_URL"])
    app.extensions["survival_model"] = JsonSurvivalModel.load(_local_path(app.config["MODEL_PATH"]))
    database = _local_path(app.config["DATABASE"])
    app.config["DATABASE"] = str(database)
    _initialize_database(database)
    app.add_url_rule("/", view_func=index)
    app.add_url_rule("/about", view_func=about)
    app.add_url_rule("/team", view_func=contact)
    app.add_url_rule("/Team", view_func=contact)
    app.add_url_rule("/dashboard", view_func=dashboard)
    app.add_url_rule("/predict", view_func=predict, methods=["POST"])
    app.add_url_rule("/result", view_func=result)
    return app


def index() -> str:
    """Render the passenger form using the same categories as model/history."""
    return render_template("index.html", sex_labels=SEX_LABELS, class_labels=CLASS_LABELS,
                           embarked_labels=EMBARKED_LABELS)


def about() -> str:
    """Explain the educational model and its limitations."""
    return render_template("about.html")


def contact() -> str:
    """Render original contributor attribution; support both historical URL cases."""
    return render_template("team.html")


def dashboard() -> ResponseReturnValue:
    """Link to the separately managed dashboard, never starting a service."""
    url = current_app.config["DASHBOARD_URL"]
    return redirect(url) if url else render_template("dashboard.html")


def _form_features() -> list[int | float]:
    fields = [("Pclass", int, 1, 3), ("Gender", int, 0, 1), ("Age", float, 0, 120),
              ("SibSp", int, 0, 20), ("Parch", int, 0, 20), ("Fare", float, 0, 100_000),
              ("Embarked", int, 0, 2)]
    features = []
    for name, convert, minimum, maximum in fields:
        try:
            value = convert(request.form.get(name, ""))
        except ValueError as error:
            raise ValueError(f"{name}: enter a valid {'integer' if convert is int else 'number'}") from error
        if not minimum <= value <= maximum or not math.isfinite(value):
            raise ValueError(f"{name}: enter a value between {minimum} and {maximum}")
        features.append(value)
    return features


def predict() -> ResponseReturnValue:
    """Validate submitted features, predict with the configured model, and persist."""
    try:
        features = _form_features()
    except ValueError as error:
        return render_template("error.html", message=str(error)), 400
    probability = current_app.extensions["survival_model"].probability(features)
    survived = int(probability >= 0.5)
    with closing(sqlite3.connect(current_app.config["DATABASE"])) as connection, connection:
        cursor = connection.execute("""
            INSERT INTO predictions (pclass,gender,age,sibsp,parch,fare,embarked,prediction,Probability)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (*features, survived, probability))
        prediction_id = cursor.lastrowid
    return redirect(url_for("result", id=prediction_id))


def _prediction_label(value: object) -> str:
    # Old numpy SQLite adapters stored integer scalars as raw 1/4/8-byte blobs.
    if isinstance(value, bytes) and len(value) in (1, 4, 8):
        if value == b"\x00" * len(value):
            value = 0
        elif value in (b"\x01" + b"\x00" * (len(value) - 1), b"\x00" * (len(value) - 1) + b"\x01"):
            value = 1
    return {0: "Not survived", 1: "Survived"}.get(value, "Unknown")


def _history(record_id: int | None = None) -> list[dict]:
    with closing(sqlite3.connect(current_app.config["DATABASE"])) as connection:
        connection.row_factory = sqlite3.Row
        if record_id is None:
            rows = connection.execute("""
                SELECT id,pclass,gender,age,sibsp,parch,fare,embarked,prediction,Probability
                FROM predictions ORDER BY id DESC LIMIT 5
            """).fetchall()
        else:
            rows = connection.execute("""
                SELECT id,pclass,gender,age,sibsp,parch,fare,embarked,prediction,Probability
                FROM predictions WHERE id = ?
            """, (record_id,)).fetchall()
    history = []
    for row in rows:
        record = dict(row)
        record.update(pclass=CLASS_LABELS.get(row["pclass"], "Unknown"),
                      gender=SEX_LABELS.get(row["gender"], "Unknown"),
                      embarked=EMBARKED_LABELS.get(row["embarked"], "Unknown"),
                      prediction=_prediction_label(row["prediction"]))
        history.append(record)
    return history


def result() -> ResponseReturnValue:
    """Render a saved result/history; malformed/missing requested IDs return 400/404."""
    history = _history()
    selected = history[0] if history else None
    if "id" in request.args:
        record_id = request.args.get("id", type=int)
        if record_id is None or not 1 <= record_id <= 2**63 - 1:
            return render_template("error.html", message="Invalid saved prediction ID"), 400
        selected = next((row for row in history if row["id"] == record_id), None)
        if selected is None:
            saved = _history(record_id)
            if not saved:
                return render_template("error.html", message="Saved prediction not found"), 404
            selected = saved[0]
    return render_template("result.html", recent_predictions=history, latest=selected)


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
