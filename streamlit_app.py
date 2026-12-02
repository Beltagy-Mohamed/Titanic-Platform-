"""Historical Titanic dashboard; launch once with `streamlit run streamlit_app.py`."""

import math
from pathlib import Path

import streamlit as st
import matplotlib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from dashboard_filters import (
    EMBARKED_CHOICES,
    PCLASS_CHOICES,
    SEX_CHOICES,
    SURVIVED_CHOICES,
    DashboardFilters,
    filter_passengers,
)

# Streamlit renders on worker threads; GUI backends such as TkAgg are unsafe there.
matplotlib.use("Agg")
st.set_page_config(page_title="Titanic Dashboard", page_icon=":ship:")

# Titanic Overview
overview = """
The Titanic Dashboard offers a comprehensive exploration of the iconic Titanic voyage, providing insights into the demographics, distribution, and survival outcomes of its passengers. This analysis is based on the well-known Titanic dataset, encompassing information about passengers' age, gender, class, fare, and more.

### **Titanic Overview:**
The RMS Titanic, a British passenger liner, embarked on its maiden voyage from Southampton to New York City on April 10, 1912. Tragically, the ship struck an iceberg and sank in the North Atlantic Ocean on April 15, 1912, resulting in one of the most infamous maritime disasters in history.

### **Dashboard Controls:**
Navigate through the dashboard controls on the sidebar to explore different aspects of the Titanic dataset. Adjust age and fare sliders, filter by passenger class, survival status, embarked location, and gender to tailor your analysis. The "Clear Filters" button resets the selections.

### **Data Analysis and Visualization:**
Explore the distribution of passengers' ages and fares through interactive histograms. Understand the survival count by gender, distribution of embarked locations, passenger class breakdown, and the prevalence of siblings/spouses and parents/children on board.

### **Statistics:**
On the sidebar, find the mean age and fare values for the currently selected filters, providing a quick overview of the dataset.

This Titanic Dashboard aims to engage users in a visual and informative journey, shedding light on the historical context and diverse aspects of the Titanic voyage.
"""

# Display the overview
st.markdown(overview)

@st.cache_data
def load_data() -> pd.DataFrame:
    """Read the bundled CSV relative to this script, not the caller's directory."""
    return pd.read_csv(Path(__file__).resolve().with_name("titanic.csv"))


titanic_data = load_data()
defaults = {
    "age_range": (math.floor(titanic_data["Age"].min()), math.ceil(titanic_data["Age"].max())),
    "fare_range": (math.floor(titanic_data["Fare"].min()), math.ceil(titanic_data["Fare"].max())),
    "pclass": "All", "survived": "All", "embarked": "All", "sex": "All",
}


def reset_filters() -> None:
    """Reset persistent widget state before Streamlit rebuilds the next run."""
    for key, value in defaults.items():
        st.session_state[key] = value

# Title and Subtitle
st.title("Titanic Dashboard")
st.sidebar.title("Dashboard Controls")

# Sidebar controls for age slicer
age_slider = st.sidebar.slider(
    "Select Age Range",
    min_value=defaults["age_range"][0],
    max_value=defaults["age_range"][1],
    value=defaults["age_range"],
    step=1,
    key="age_range",
)

# Sidebar controls for fare slicer
fare_slider = st.sidebar.slider(
    "Select Fare Range",
    min_value=defaults["fare_range"][0],
    max_value=defaults["fare_range"][1],
    value=defaults["fare_range"],
    step=1,
    key="fare_range",
)


# Sidebar controls for Pclass filter
selected_pclass = st.sidebar.selectbox(
    "Filter by Passenger Class",
    list(PCLASS_CHOICES), key="pclass",
)

# Sidebar controls for Survived filter
selected_survived = st.sidebar.selectbox(
    "Filter by Survival", list(SURVIVED_CHOICES), key="survived",
)

# Sidebar controls for Embarked filter
selected_embarked = st.sidebar.selectbox(
    "Filter by Embarked Location",
    list(EMBARKED_CHOICES), key="embarked",
)

# Sidebar controls for Sex filter
selected_sex = st.sidebar.selectbox("Filter by Gender", list(SEX_CHOICES), key="sex")

# Clear button
st.sidebar.button("Clear Filters", on_click=reset_filters)

# Data for selected range and filters
filtered_data = filter_passengers(titanic_data, DashboardFilters(
    age_range=age_slider, fare_range=fare_slider, pclass=selected_pclass,
    survived=selected_survived, embarked=selected_embarked, sex=selected_sex,
))
st.caption(
    "All charts and statistics use the same inclusive age/fare ranges. "
    f"Numeric ranges exclude unknown values ({titanic_data['Age'].isna().sum()} missing ages "
    f"and {titanic_data['Fare'].isna().sum()} missing fares in the source)."
)
st.metric("Passengers selected", len(filtered_data))

# Mean of Age and Fare
mean_age = filtered_data["Age"].mean()
mean_fare = filtered_data["Fare"].mean()
st.sidebar.subheader("Statistics:")
st.sidebar.text(f"Mean Age: {mean_age:.2f} years" if not filtered_data.empty else "Mean Age: unavailable")
st.sidebar.text(f"Mean Fare: {mean_fare:.2f} recorded units" if not filtered_data.empty else "Mean Fare: unavailable")

if filtered_data.empty:
    st.info("No passengers match these filters. Change a range or use Clear Filters.")
    st.stop()

# Histogram for Age
st.subheader("Distribution of Passengers by Age")
fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(data=filtered_data, x="Age", bins=20, kde=True, ax=ax)
ax.set_xlabel("Age")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

# Histogram for Fare
st.subheader("Distribution of Passengers by Fare")
fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(data=filtered_data, x="Fare", bins=20, kde=True, ax=ax)
ax.set_xlabel("Fare")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

# Count plot for Sex and Hue Survived
st.subheader("Survival Count by Gender")
fig, ax = plt.subplots(figsize=(10, 6))
sns.countplot(data=filtered_data, x="Sex", hue="Survived", ax=ax)
ax.set_xlabel("Gender")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

# Count plot for Embarked
st.subheader("Embarked Locations")
fig, ax = plt.subplots(figsize=(10, 6))
if filtered_data["Embarked"].notna().any():
    sns.countplot(data=filtered_data, x="Embarked", ax=ax)
else:
    ax.text(0.5, 0.5, "Embarkation unknown for this selection", ha="center", va="center")
ax.set_xlabel("Embarked Location")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

# Pie chart for Pclass
st.subheader("Passenger Class Distribution")
fig, ax = plt.subplots(figsize=(10, 6))
pclass_counts = filtered_data["Pclass"].value_counts()
ax.pie(
    pclass_counts,
    labels=pclass_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.85,
)
ax.set_title("Passenger Class Distribution")
st.pyplot(fig)
plt.close(fig)

# Pie chart for SibSp
st.subheader("Siblings/Spouses Distribution")
fig, ax = plt.subplots(figsize=(10, 6))
sibsp_counts = filtered_data["SibSp"].value_counts()
ax.pie(
    sibsp_counts,
    labels=sibsp_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.85,
)
ax.set_title("Siblings/Spouses Distribution")
st.pyplot(fig)
plt.close(fig)

# Pie chart for Parch
st.subheader("Parents/Children Distribution")
fig, ax = plt.subplots(figsize=(10, 6))
parch_counts = filtered_data["Parch"].value_counts()
ax.pie(
    parch_counts,
    labels=parch_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.85,
)
ax.set_title("Parents/Children Distribution")
st.pyplot(fig)
plt.close(fig)
