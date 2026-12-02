"""Pure, shared dashboard filtering; display labels are never parsed as integers."""

import math
from dataclasses import dataclass

import pandas as pd

from model import CLASS_LABELS

PCLASS_CHOICES = {"All": None, **{f"{label} ({code})": code for code, label in CLASS_LABELS.items()}}
SURVIVED_CHOICES = {"All": None, "Survived": 1, "Not Survived": 0}
EMBARKED_CHOICES = {"All": None, "Cherbourg (C)": "C", "Queenstown (Q)": "Q", "Southampton (S)": "S"}
SEX_CHOICES = {"All": None, "Male": "male", "Female": "female"}


@dataclass(frozen=True)
class DashboardFilters:
    """Inclusive numeric bounds and exact categorical labels; None means no range."""

    age_range: tuple[float, float] | None = None
    fare_range: tuple[float, float] | None = None
    pclass: str = "All"
    survived: str = "All"
    embarked: str = "All"
    sex: str = "All"


def filter_passengers(data: pd.DataFrame, filters: DashboardFilters) -> pd.DataFrame:
    """Return a filtered copy; reject invalid bounds/categories; exclude unknown ranged values."""
    mask = pd.Series(True, index=data.index)
    for column, bounds in (("Age", filters.age_range), ("Fare", filters.fare_range)):
        if bounds is None:
            continue
        if (len(bounds) != 2 or not all(math.isfinite(value) for value in bounds)
                or bounds[0] < 0 or bounds[0] > bounds[1]):
            raise ValueError(f"Invalid {column} filter range")
        mask &= data[column].between(*bounds, inclusive="both")
    selections = (("Pclass", filters.pclass, PCLASS_CHOICES),
                  ("Survived", filters.survived, SURVIVED_CHOICES),
                  ("Embarked", filters.embarked, EMBARKED_CHOICES),
                  ("Sex", filters.sex, SEX_CHOICES))
    for column, label, choices in selections:
        if label not in choices:
            raise ValueError(f"Invalid {column} filter")
        value = choices[label]
        if value is not None:
            mask &= data[column].eq(value)
    return data.loc[mask].copy()
