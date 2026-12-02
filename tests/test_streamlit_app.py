from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("selected", ["First Class (1)", "Second Class (2)", "Third Class (3)"])
def test_each_passenger_class_filters_without_integer_conversion_crash(selected, monkeypatch):
    monkeypatch.chdir(ROOT)
    dashboard = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    dashboard.selectbox[0].select(selected).run()

    assert not dashboard.exception


def test_age_and_fare_sliders_change_displayed_statistics(monkeypatch):
    monkeypatch.chdir(ROOT)
    source = pd.read_csv(ROOT / "titanic.csv")
    expected = source[source.Age.between(20, 30) & source.Fare.between(10, 20)]
    dashboard = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    dashboard.slider[0].set_range(20, 30)
    dashboard.slider[1].set_range(10, 20).run()

    statistics = [element.value for element in dashboard.sidebar.text]
    assert f"Mean Age: {expected.Age.mean():.2f} years" in statistics
    assert f"Mean Fare: {expected.Fare.mean():.2f} recorded units" in statistics


def test_clear_filters_resets_real_widget_state_to_full_ranges():
    source = pd.read_csv(ROOT / "titanic.csv")
    dashboard = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    initial_ranges = [slider.value for slider in dashboard.slider]
    dashboard.slider[0].set_range(20, 30)
    dashboard.selectbox[0].select("First Class (1)").run()

    dashboard.button[0].click().run()

    assert not dashboard.exception
    assert [slider.value for slider in dashboard.slider] == initial_ranges
    assert [select.value for select in dashboard.selectbox] == ["All"] * 4
    assert int(dashboard.metric[0].value) == len(source.dropna(subset=["Age", "Fare"]))


def test_empty_selection_is_explained_without_attempting_empty_pie_charts():
    dashboard = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    dashboard.slider[0].set_range(80, 80)

    dashboard.slider[1].set_range(0, 0).run()

    assert not dashboard.exception
    assert dashboard.metric[0].value == "0"
    assert "No passengers match" in dashboard.info[0].value
    assert "Mean Age: unavailable" in [element.value for element in dashboard.sidebar.text]


def test_dashboard_resolves_csv_from_script_and_releases_figures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    dashboard = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    assert not dashboard.exception
    assert int(dashboard.metric[0].value) == 714
    assert plt.get_fignums() == []
    assert plt.get_backend().lower() == "agg"


def test_fare_summary_does_not_invent_an_unverified_currency():
    dashboard = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    summaries = [element.value for element in dashboard.sidebar.text]

    assert any("recorded units" in summary for summary in summaries)
    assert not any("$" in summary for summary in summaries)
