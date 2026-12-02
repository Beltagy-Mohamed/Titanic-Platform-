# Titanic Data Analysis and Survival Explorer

An educational Titanic project: a Flask prediction form, local SQLite result
history, and a separately launched Streamlit exploration dashboard. Predictions
describe associations in historical passenger records, not an individual's fate
or a validated safety decision. No model-accuracy or production-readiness claim
is made here.

## Setup (Python 3.11)

Run these commands from this repository. PowerShell examples use a project-local
environment; no global packages are required:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The manifest pins direct dependencies, not every transitive dependency. Do not
run notebook cells as setup: the historical notebook writes and loads pickle.

## Model safety and explicit build

**Never load `titanic_model.pkl`.** Its training environment, producer identity,
feature manifest and chain of custody are not established. It remains a
historical artifact, is not imported by either service, and compatibility with
the repaired app is **unverified**. The stored notebook/results are historical,
not newly reproduced metrics.

The app requires a separately built, versioned **JSON** logistic-regression
artifact; there is no pickle/joblib fallback or invented default predictor.
Missing or incompatible models fail at startup with instructions. Rebuilding
creates a new model, not a conversion or a claim of binary compatibility.

The builder writes a temporary file beside the requested model, closes it and
validates the serialized artifact before atomically replacing the destination.
A rejected model or ordinary write/replacement failure leaves the previous
model intact and removes the temporary file. This is not a power-loss durability
guarantee. The loader accepts at most 1,000,000 bytes, reading only that limit
plus one byte from one binary handle before decoding the captured UTF-8 JSON.

`titanic.csv` is the included 891-row passenger dataset. Its original acquisition
URL and redistribution license are not recorded in this repository. The bytes
can be audited safely as CSV, but inclusion is not proof of provenance or a
license grant. Before distributing a trained model or deploying, establish the
permitted source, license/terms and intended use. Alternatively provide a trusted,
licensed CSV with the same schema. No download occurs automatically.

For an explicitly acknowledged **local educational** rebuild of the included
CSV (this records the uncertainty; it does not resolve it):

```powershell
.\.venv\Scripts\python.exe train_model.py --data titanic.csv --output instance/model.json --source "Included repository CSV; original acquisition provenance unverified" --license-note "Redistribution permission unverified; local educational verification only"
```

For approved data, replace `--data`, `--source` and `--license-note` with the real
path, source/version and applicable terms. The manifest records the exact SHA-256,
row counts, fixed seed and library version; these statements are operator
attestations, not a digital signature. Do not trust arbitrary JSON model files
merely because they cannot execute pickle code.

The builder validates the CSV schema/categories, uses a stratified 80/20 split
with seed 42, and fits median imputation, standardization and logistic regression
on the training partition only. It exports numeric coefficients/scales rather
than executable objects. The held-out partition is not used to fit preprocessing
or the estimator. No held-out performance is advertised by this build command;
independent evaluation/calibration is still required.

Training CSV columns are `Pclass, Sex, Age, SibSp, Parch, Fare, Embarked,
Survived` (extra columns are ignored). Use raw `male`/`female` sex strings and
`Q`/`S`/`C` embarkation codes, with observed binary `Survived` labels 0/1.
Missing numerical features/embarkation can be imputed from training data; missing
class, sex or outcome and unsupported categories/measurements are rejected.
At least ten rows and two examples of each outcome are required for the split;
an entirely missing training feature is rejected, not silently dropped.

### Shared feature contract

`model.py` is authoritative for the versioned order and encodings:

| Position | Feature | Meaning |
|---|---|---|
| 1 | Pclass | 1 = first, 2 = second, 3 = third |
| 2 | Sex | female = 0, male = 1 (the historical notebook's encoding) |
| 3 | Age | years; decimal values accepted |
| 4 | SibSp | nonnegative integer siblings/spouses aboard |
| 5 | Parch | nonnegative integer parents/children aboard |
| 6 | Fare | recorded fare units; decimal values accepted |
| 7 | Embarked | Q = 0, S = 1, C = 2 |

The dataset's binary sex field is a historical source limitation, not a general
model of gender identity. Forms, training, saved records and history labels use
the same encoding. Legacy SQLite prediction blobs containing a numpy integer 0/1
are displayed without deserializing Python objects. New predictions are stored
as native SQLite integers and real-valued probabilities.
The displayed binary outcome uses a survival-probability threshold of at least
50%; the probability itself is stored without early rounding.

## Launch services once, outside requests

First set the URL that **visitors' browsers can reach** for the independently
managed dashboard. This value is trusted operator configuration, not a request
parameter. Only absolute HTTP(S) origins/paths without credentials are accepted.

```powershell
$env:TITANIC_DASHBOARD_URL = "https://dashboard.your-domain.example/titanic/"
$env:TITANIC_MODEL_PATH = "$PWD/instance/model.json"
$env:TITANIC_DATABASE = "$PWD/instance/predictions.db"
.\.venv\Scripts\python.exe web.py
```

Flask's development server binds to `127.0.0.1:5000`, debug/reloader disabled.
In a **second terminal**, from the same repository:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

For a local-only demonstration, set `TITANIC_DASHBOARD_URL` to
`http://127.0.0.1:8501` before starting Flask. **Do not publish that loopback URL
to remote visitors:** it points to their own computers. An unset URL renders
setup guidance at `/dashboard`, not an incorrect localhost redirect. Repeated
visits never start a thread, process, Flask server or Streamlit instance.

For deployment, an operator must separately supervise one instance/lifecycle of
each service and proxy them behind reachable HTTPS URLs with authentication,
limits and logging. A WSGI server can use `web:create_app()`; do not expose the
development servers or debugger. This repo does not provision infrastructure.
Stop each locally launched service with Ctrl+C. No app route starts or stops it.

The default database is `instance/predictions.db`, created on explicit app
startup. The committed historical `titanic_database.db` is **not opened or
modified by default**. Relative configured paths resolve from the repository,
not the shell's working directory. Keep runtime files private and outside Git.

## Recovery and rollback

Stop both services before changing their code/configuration. Keep a private,
known-good copy of `instance/`, including `instance/model.json` and any new
prediction database, before rebuilding or switching versions. These ignored
runtime files are not restored by Git. A failed build preserves the existing
model; a successful rebuild replaces it, so retain a separate backup if needed.
Restore only vetted JSON models compatible with the code's feature contract.

**Do not blindly revert to the historical baseline as a runnable rollback.**
That code is broken and loads the untrusted historical pickle. Use a separately
vetted safe code/model snapshot, or keep the demo stopped. Never reintroduce a
pickle fallback to bypass a missing/incompatible JSON model error, and do not
overwrite or migrate the committed historical database as a recovery step.

## Pages and dashboard behavior

- `/`: passenger form; POST `/predict` validates input and saves a real prediction.
- `/result`: the latest saved result and five recent records. Prediction redirects
  use a saved `id`, so interleaved submissions show the correct stored result;
  caller-supplied probability/outcome values cannot override it. Invalid IDs are
  400, absent records are 404, and empty history renders normally.
- `/about`, `/team` (and historical `/Team`): project context and contributors.
- `/dashboard`: redirects to the configured dashboard or explains configuration.

Streamlit retains the original overview, histograms, categorical/pie charts and
mean-age/fare summaries. All use one filtered frame. Passenger-class labels map
explicitly to 1/2/3; age and fare ranges are **inclusive**. A numeric range cannot
locate unknown values: rows with missing age/fare are excluded while that range
is active (including the default full numeric extent). The UI reports that policy
and counts. Clear Filters resets actual widget state to full ranges and All
categories, not just local variables. Empty combinations show a message rather
than attempting invalid empty pie charts. Charts close their figures after use.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check web.py model.py train_model.py dashboard_filters.py streamlit_app.py tests
```

Tests cover real Flask/Jinja rendering, both sex encodings through form/database/
history, decimal inputs, malformed inputs, model validation, reproducible model
build, every class, range boundaries, missing ages, empty subsets and Streamlit
widget changes/reset. Model-test coefficients and malformed CSV fixtures are
synthetic test data, not historical research results. The rebuild integration
test trains a fresh numeric model from the included CSV; no historical pickle is
read. Automated Streamlit widget tests are not a full visual browser audit.

## Security and scope limits

This is a local educational demo, not a multi-user production service. History
is shared among visitors and has no authentication, per-user isolation, CSRF
protection, retention policy or rate limiting. Do not submit private personal
data or expose it publicly as-is. SQLite writes are parameterized, form values
are validated, Jinja escapes output and request size is bounded, but those are
not a security certification. Dependencies are pinned for repeatable testing,
not asserted free of vulnerabilities. Historical notebook, PBIX, PPTX, pickle
and database artifacts are preserved; their execution/refresh is not part of
application startup or this verification.

## Files and contributors

`web.py` is the Flask entry point; `templates/` and `static/site.css` are its real
views/assets. `streamlit_app.py` uses `dashboard_filters.py`. `train_model.py`
builds the safe artifact consumed by `model.py`. The original notebook remains
an educational historical analysis, not the canonical build pipeline.

Original contributors: Beltagy Mohamed, Ali Mohamed, Mohamed Ahmed,
Abdelrahman Ramadan and Ziad Selim.
