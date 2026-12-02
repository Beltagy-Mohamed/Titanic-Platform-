"""Loopback integration smoke: a freshly trained model and one real server lifecycle."""

import threading
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from werkzeug.serving import make_server

from train_model import build_model
from web import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_fresh_json_model_serves_real_http_pages_prediction_and_history(tmp_path):
    artifact = tmp_path / "trained.json"
    build_model(ROOT / "titanic.csv", artifact, source="Included CSV; provenance unverified",
                license_note="Local educational smoke only; redistribution unverified")
    app = create_app({"MODEL_PATH": str(artifact), "DATABASE": str(tmp_path / "predictions.db"),
                      "DASHBOARD_URL": "", "TESTING": True})
    server = make_server("127.0.0.1", 0, app)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    try:
        for path in ("/", "/about", "/Team", "/team", "/result", "/dashboard", "/static/site.css"):
            with urlopen(origin + path, timeout=5) as response:
                assert response.status == 200
                assert response.read()
        form = {"Pclass": 1, "Gender": 0, "Age": 28.5, "SibSp": 0,
                "Parch": 0, "Fare": 40.25, "Embarked": 1}
        request = Request(origin + "/predict", data=urlencode(form).encode(), method="POST")

        with urlopen(request, timeout=5) as response:
            history = response.read().decode("utf-8")

        assert "Female" in history
        assert "28.5" in history
        assert "40.25" in history
        assert "Estimated survival probability" in history
    finally:
        server.shutdown()
        worker.join(timeout=5)
        server.server_close()
    assert not worker.is_alive()
