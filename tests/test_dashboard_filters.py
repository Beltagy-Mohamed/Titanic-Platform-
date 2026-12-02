import pandas as pd
import pytest

from dashboard_filters import DashboardFilters, filter_passengers


@pytest.fixture
def passengers():
    return pd.DataFrame({
        "Pclass": [1, 2, 3, 3], "Age": [20.0, 30.0, 40.0, None],
        "Fare": [10.0, 20.0, 30.0, 15.0], "Sex": ["female", "male", "female", "male"],
        "Survived": [1, 0, 1, 0], "Embarked": ["S", "C", "Q", None],
    })


@pytest.mark.parametrize("label,expected", [
    ("All", [0, 1, 2, 3]), ("First Class (1)", [0]),
    ("Second Class (2)", [1]), ("Third Class (3)", [2, 3]),
])
def test_class_labels_select_actual_class_values(passengers, label, expected):
    result = filter_passengers(passengers, DashboardFilters(pclass=label))

    assert list(result.index) == expected


def test_age_and_fare_boundaries_are_inclusive_and_unknown_ages_excluded(passengers):
    result = filter_passengers(passengers, DashboardFilters(age_range=(20, 30), fare_range=(10, 20)))

    assert list(result.index) == [0, 1]


def test_all_categorical_filters_compose_on_same_population(passengers):
    result = filter_passengers(passengers, DashboardFilters(
        pclass="Third Class (3)", survived="Survived", sex="Female", embarked="Queenstown (Q)"))

    assert list(result.index) == [2]


def test_empty_combination_is_a_valid_empty_frame(passengers):
    result = filter_passengers(passengers, DashboardFilters(age_range=(70, 80)))

    assert result.empty
    assert list(result.columns) == list(passengers.columns)


def test_filters_do_not_modify_source_data(passengers):
    original = passengers.copy(deep=True)

    filter_passengers(passengers, DashboardFilters(age_range=(20, 30)))

    pd.testing.assert_frame_equal(passengers, original)


def test_missing_fares_are_excluded_only_when_fare_range_is_active(passengers):
    passengers.loc[1, "Fare"] = float("nan")

    result = filter_passengers(passengers, DashboardFilters(fare_range=(0, 100)))

    assert list(result.index) == [0, 2, 3]
    assert list(filter_passengers(passengers, DashboardFilters()).index) == [0, 1, 2, 3]


def test_fractional_infant_age_is_not_truncated(passengers):
    passengers.loc[0, "Age"] = 0.42

    result = filter_passengers(passengers, DashboardFilters(age_range=(0, 1)))

    assert list(result.index) == [0]
    assert result.loc[0, "Age"] == 0.42


@pytest.mark.parametrize("options", [
    DashboardFilters(age_range=(30, 20)), DashboardFilters(fare_range=(float("nan"), 20)),
    DashboardFilters(pclass="Fourth Class"), DashboardFilters(sex="unknown"),
])
def test_invalid_filter_values_are_rejected(passengers, options):
    with pytest.raises(ValueError, match="filter|range"):
        filter_passengers(passengers, options)
