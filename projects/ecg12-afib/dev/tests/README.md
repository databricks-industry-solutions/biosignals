# dev/tests/: optional local checks (not deployed)

Optional `pytest` checks (pytest is a Python test runner) to run on your own computer before you
deploy.

- **Where they run:** on your computer, with Python 3.11, and on every pull request that changes
  this project, `AGENTS.md` or the agent skill
  ([`.github/workflows/ecg12-afib-tests.yml`](../../../../.github/workflows/ecg12-afib-tests.yml),
  the same script, no workspace credentials). They aren't deployed (bundle sync excludes `dev/**`).
- **What they check:** code logic, from the 12-lead formulas to the dashboard's queries (table below).
- **What they can't check:** anything in a workspace, such as a Unity Catalog tag policy on a key the
  notebooks write (`GOVERNED_TAG_VALUES` in `conftest.py` lists the values the notebooks may write;
  add your workspace's policies there), or what the serverless environments install.
- **The real pre-deployment check is a live run:** the SETUP job, then one DAILY run, before you
  unpause the DAILY schedule ([`../../docs/deploy.md`](../../docs/deploy.md)).

## What each file checks

| File | What it checks |
|---|---|
| `test_ecg_signal_gen.py` | The 12-lead generator (`common/ecg_signal_gen.py`): the derived-lead formulas and the class counts in a batch |
| `test_patient_info.py` | The synthetic patient record (`common/patient_info.py`) |
| `test_training.py` | Training data, the training loop and layer table, sample-signal plots |
| `test_evaluation.py` | Metrics, the validation gate's threshold check, evaluation tables and figures |
| `test_scoring_and_io.py` | Names and checks in `common/config.py`; scoring and table reads and writes against small stand-ins; the schema-ownership record; scoring on local Spark |
| `test_tracking.py` | The SETUP job's MLflow experiment gets created and used, also for a service principal with no home folder |
| `test_notebooks.py` | The workflow notebooks' code, read but not run: parameters, MLflow runs, `%pip` lines, and `05_`'s endpoint updates and ownership checks against a stand-in for Model Serving |
| `test_setup_flow_local.py` | A local run of SETUP (`01_` to `04_`) with stand-ins for Unity Catalog and MLflow, including a second deployment being stopped |
| `test_daily_flow_local.py` | A local run of DAILY (`06_` to `08_`), then every dashboard query on the tables it wrote |
| `test_deployment_path.py` | How `05_` tells an express deployment from a standard one, from build logs and endpoint events |
| `test_repo_consistency.py` | One source of truth across the repo: the app's copy of `common/`, bundle variables and targets, the settings template, `deploy.sh` (with a stand-in CLI), job compute and `%pip` pins, the dashboard, no workspace-specific values, the agent skill's two copies |
| `test_app_backend.py` | The app's backend: shared rate limits and warm-up cache, and its routes against a stand-in serving client |

For the exact checks, read the test file: each test's name says what it checks, and most have a
docstring with more.

## Running them

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
dev/tests/run_tests_python311.sh            # = the command below
dev/tests/run_tests_python311.sh dev/tests/test_scoring_and_io.py -v
```

- **Python 3.11 only.** pyspark 3.5.3 uses its own bundled cloudpickle 2.2.1, which predates
  Python 3.12 support; on Python 3.14 the local Spark tests fail with a `RecursionError`.
- **The script** runs pytest in a throwaway `uv` environment (`uv run --isolated`: nothing is
  installed into a project or the system Python) with every dependency pinned, and passes its
  arguments to pytest (default `dev/tests -q`; paths are relative to `projects/ecg12-afib`). It
  needs `uv` and a Java runtime.
- **The models' torch and cloudpickle** (2.11.0 and 3.1.1, `MODEL_PIP_REQUIREMENTS` in
  `common/config.py`), so the pickle-and-load check loads the models as the jobs and serving do.
  numpy 1.26.4 and pandas 2.2.3 are the suite's own; the models name numpy 2.3.4 and pandas 2.3.3.
- **No warnings:** plots draw off-screen, and known deprecation warnings from pyspark and matplotlib
  are filtered by exact message (`THIRD_PARTY_WARNINGS` in `conftest.py`).

The script runs this command:

```bash
uv run --no-project --isolated --python 3.11 \
  --with numpy==1.26.4 --with scipy==1.11.4 --with pandas==2.2.3 \
  --with neurokit2==0.2.12 --with PyWavelets==1.4.1 --with matplotlib==3.10.0 --with pyyaml==6.0.3 \
  --with pytest==9.1.1 --with cloudpickle==3.1.1 --with torch==2.11.0 \
  --with pyspark==3.5.3 \
  python -B -m pytest -p no:cacheprovider dev/tests -q
```

**App backend routes.** The route tests in `test_app_backend.py` need the app's own dependencies
(FastAPI, databricks-sdk) and the `_metadata.py` / `_version.py` files the app build writes
(`app/build_from_lockfiles.sh`); without them they skip. Run them in the app's locked environment,
with pytest and `httpx2` (the HTTP client of FastAPI's test client) added for this run only:

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
uv run --project app --frozen --with pytest==9.1.1 --with httpx2==2.16.2 \
  python -B -m pytest -p no:cacheprovider dev/tests/test_app_backend.py -q
```

**Without the script,** `python -m pytest dev/tests` (from `projects/ecg12-afib`; `conftest.py` adds
that folder to `sys.path`) needs numpy, scipy, pandas, neurokit2 and pyyaml; tests whose extras are
missing skip:

- `torch` + `cloudpickle`: the training loop and layer table, and the check that pickles each
  training notebook's inline model the way MLflow does and loads it where `common` can't be
  imported, as on a serving endpoint.
- a local `pyspark` + Java: scoring on the driver, reading a training split, the local SETUP and
  DAILY runs, and the dashboard queries.

None of the tests runs a notebook on Databricks, and `05_` (endpoints) is never run.
