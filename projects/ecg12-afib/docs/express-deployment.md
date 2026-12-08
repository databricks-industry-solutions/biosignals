# Express deployment for the serving endpoints

[← ecg12-afib README](../README.md)

On AWS and Azure, the two serving endpoints (`<endpoint_prefix>_arr`, `<endpoint_prefix>_afib`)
start through Model Serving's **express deployment** path, with nothing to switch on (both did in
our tests). On Google Cloud, expect the standard path ([Differences between clouds](#differences-between-clouds)).

Abbreviations: CPU / GPU (central / graphics processing unit), CUDA (NVIDIA's GPU computing
platform), PyPI (the Python Package Index), CLI (Databricks command-line interface), URL (web
address).

> **Reference:** [Express deployments for model serving endpoints](https://docs.databricks.com/aws/en/machine-learning/model-serving/express-deployments) (AWS) · [the same page for Azure](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/express-deployments) · [for Google Cloud](https://docs.databricks.com/gcp/en/machine-learning/model-serving/express-deployments)

## What express deployment is

To start a custom model, Model Serving needs a Python environment with the model's packages:

- **Standard path:** it builds a container image, running `pip install` on the requirements
  (for a PyTorch model, including the CUDA libraries that come with `torch`). Here an endpoint took
  about 21 minutes to be ready.
- **Express path:** "Databricks automatically prepares and reuses compatible model environments
  when you create or update an endpoint." In our tests an endpoint was ready 5 to 10 minutes after
  the create or update started.

It is for **custom MLflow models**, such as these PyTorch models, on CPU or GPU endpoints.

## Why this project's models are eligible

The docs' conditions: the model is logged with MLflow from Databricks compute, and its recorded
runtime, Python version and dependencies are compatible with the serving compute. Things that
prevent it include missing runtime metadata, Conda-only environments or PySpark, editable / Git /
URL / package-index entries in the pip requirements, CUDA-tagged versions, and, outside this
project's control, files over the size limits or a customer-managed key for managed services.

| Where | What it does |
|---|---|
| `common/config.py` (`MODEL_PIP_REQUIREMENTS`) | One short list of exact package versions, matching the training environment, with no CUDA tags or URLs: mlflow, cloudpickle, numpy, pandas and torch (2.11.0 without the environment's `+cu130` tag). Exact versions make the pickled model load with the versions it was saved with |
| `workflow/02_train_arr_model.py`, `workflow/03_train_afib_model.py` | Log each model with `pip_requirements=config.MODEL_PIP_REQUIREMENTS`, so MLflow records that list instead of guessing one from the training notebook |
| `resources/ecg12_afib_setup.job.yml` | Trains on a named serverless AI Runtime environment, so the model records its runtime and Python version |
| `workflow/05_serve_endpoints.py` | Creates or updates the endpoints as usual; Model Serving picks the express path on its own |

The project does not use MLflow's explicit route, `env_pack`: it packs the whole training
environment, gigabytes of GPU libraries that the CPU endpoints don't need.

## What the notebooks install

The notebooks that log, load or serve the models all install MLflow 3.18.0 (`mlflow-skinny`) over
the version their environment ships. `07_` and `08_` also install torch 2.11.0's CPU build from
PyTorch's CPU-only index (PyPI's is the CUDA build); if serverless compute cannot reach
`download.pytorch.org`, remove that `--index-url=...`. No notebook installs a package version below
the one its environment ships. Per-notebook versions: the comment above `MODEL_PIP_REQUIREMENTS` in
`common/config.py`.

## Where it happens

Model Serving prepares the environment when `05_` creates or updates an endpoint. Both models have
the same package list, so they share **one** prepared environment. The DAILY job loads the models
itself, so express deployment does not apply there.

## How to check it

**In the workspace:** Serving > the endpoint > **Logs** > **Build logs**, with the served model version
selected. On the express path the log is a few lines after

```text
This environment was prepared ahead of time by express deployment and is shared by models with identical requirements.
```

On the standard path it is a long container build log with `pip install` output.

**From the CLI:**

```bash
# Build log of a served model (served model name = <endpoint>-<model version>)
databricks serving-endpoints build-logs <endpoint> <endpoint>-<model-version> -p <profile>

# Endpoint events: express shows "Model artifact preparation", standard shows "Container image creation"
databricks api get /api/2.0/serving-endpoints/<endpoint>/events -p <profile>
```

**In `05_`'s output:** one line per endpoint, for example:

```text
bio_ecg12_arr-5: EXPRESS deployment (environment prepared in 2m47s; no container image build)
```

### How `05_` decides the path

`05_` reads the served model's build log and the endpoint's events, then tags the endpoint
`deployment` = `express`, `standard` or `unknown` (shown on the Serving page with its other tags).
The tag is for information only: the endpoint serves either way, and anything other than `express`
prints a warning, not an error.

| What `05_` finds | Tag |
|---|---|
| The latest build finished "Model artifact preparation", or there was no new build and the build log says the environment "was prepared ahead of time by express deployment" | `express` |
| The latest build finished "Container image creation" | `standard` (updates take longer) |
| Anything else: a build still running, a log or events that couldn't be read, or nothing that names a path | `unknown`. The warning says why; it doesn't mean express wasn't used. |

The exact rules are in `common/deployment_path.py` and its tests.

## What to expect

- **First deployment of a new package list:** a few extra minutes to prepare the environment;
  later deployments reuse it.
- **Rerunning SETUP without a new model version:** `05_` leaves the endpoint as it is (it prints
  `<endpoint> already serves <catalog>.<schema>.<model> v<n>; no update`).
- **Scale-to-zero:** the first request after idling waits while the endpoint starts again
  ([Scale-to-zero and the app](architecture.md#scale-to-zero-and-the-app)); retry requests that
  time out meanwhile.

## Differences between clouds

The express deployment page differs by cloud (all three checked 2026-11-23):

- **[AWS](https://docs.databricks.com/aws/en/machine-learning/model-serving/express-deployments)** and **[Azure](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/express-deployments)**:
  automatic for eligible models, as above.
- **[Google Cloud](https://docs.databricks.com/gcp/en/machine-learning/model-serving/express-deployments)**:
  only through `env_pack` at registration, which this project does not use. Expect a container
  image build: the endpoints should still serve, with slower updates, and `05_` would report
  `standard` with a warning. Not yet tested.

## If it falls back to the standard path

Check the model version's recorded environment (artifacts `requirements.txt`, `MLmodel`,
`python_env.yaml`) against the blockers above. Common causes: the model was logged without
`pip_requirements`, a requirement with a CUDA tag (`torch==2.11.0+cu130`) or an index URL, or a
changed training environment whose versions no longer match `MODEL_PIP_REQUIREMENTS`.

## Changing the training environment

`MODEL_PIP_REQUIREMENTS` must match the training environment's versions (the model is saved with
`cloudpickle` there and loaded elsewhere). To move to another serverless environment version:

1. Read that environment's release notes and package list.
2. Update `MODEL_PIP_REQUIREMENTS` to its numpy, pandas, cloudpickle and torch versions (torch
   without the CUDA tag), and keep mlflow at the version every notebook that logs, loads or serves
   the models installs, never below the environment's mlflow-skinny.
3. Don't install a package version **below** what an environment ships: on serverless, that can
   stop the notebook's Python from restarting (the tests in `dev/tests` check this).
4. Run SETUP, then DAILY, and check the build log as above.

> **Reference:** [Serverless environment 6](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/six) · [AI Runtime environment 6](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/six-gpu)
