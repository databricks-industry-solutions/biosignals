# How it works: workflows, folders and scoring paths

[← ecg12-afib README](../README.md)

## Sketch

Two Lakeflow jobs (workflows) feed one app and one dashboard. The two models are an arrhythmia
(ARR) triage model and an atrial fibrillation (AFib) classifier for 12-lead electrocardiograms
(ECGs). Every table and model sits in your Unity Catalog catalog and schema, which belongs to this
one deployment (see [One schema per deployment](configuration.md#one-schema-per-deployment)).

Other abbreviations: CPU / GPU (central / graphics processing unit), AI v6 (the serverless AI
Runtime environment 6), JSON (JavaScript Object Notation, a text format for data).

The SETUP job makes the champion models; the DAILY job and the app both score with them.

```mermaid
%%{init: {'theme':'neutral', 'flowchart': {'subGraphTitleMargin': {'top': 12, 'bottom': 8}}}}%%
flowchart LR
  setup["① SETUP job<br/>train, validate,<br/>serve"] --> models[("champion models<br/>arr + afib")]
  models --> daily["② DAILY job<br/>batch scoring"]
  models --> live["③ App<br/>live scoring via endpoints"]
  daily --> dash["AI/BI dashboard"]
  live --> dash

  style setup fill:#ffffff,stroke:#1f5fbf,stroke-width:2px
  style daily fill:#ffffff,stroke:#2e7d32,stroke-width:2px
  style live fill:#ffffff,stroke:#c55a11,stroke-width:2px
```

<details>
<summary>In detail, with each section's steps and tables (click to expand)</summary>

```mermaid
%%{init: {'theme':'neutral', 'flowchart': {'subGraphTitleMargin': {'top': 12, 'bottom': 8}}}}%%
flowchart LR
  subgraph SETUP["① SETUP job: run first, and again to retrain"]
    direction TB
    g1["01 generate training data"] --> td[("training_data_12l<br/>train / val / holdout")]
    td --> t1["02 train ARR model"] & t2["03 train AFib model"]
    t1 & t2 -->|"@challenger"| v["04 validate on holdout<br/>both pass or neither"]
    v -->|"@champion"| s["05 serve endpoints"]
  end

  models[("champion models<br/>bio_ecg12_arr + bio_ecg12_afib")]

  subgraph DAILY["② DAILY job: batch scoring (paused schedule)"]
    direction TB
    g2["06 simulate incoming batch"] --> bd[("batch_data_12l_&lt;date&gt;")]
    bd --> a["07 ARR triage"] --> ah[("arr_triage_history_12l")]
    a --> c["08 AFib classify<br/>(flagged only)"] --> inf[("dailyOrweekly_arr_afib_inference_12l")]
  end

  subgraph LIVE["#nbsp;#nbsp;#nbsp;#nbsp;③ App: live scoring via endpoints#nbsp;#nbsp;#nbsp;#nbsp;"]
    direction TB
    app["Databricks App<br/>Triage → Classify"] -->|"one ECG"| ep["serving endpoints<br/>&lt;prefix&gt;_arr, &lt;prefix&gt;_afib"]
    ep --> pay[("&lt;model&gt;_payload<br/>request logs")]
  end

  dash["AI/BI dashboard<br/>(embedded in the app, full target)"]

  SETUP --> models
  models -->|"loaded directly by 07 / 08<br/>(no endpoint call)"| DAILY
  models -->|"served by the endpoints"| LIVE
  DAILY -->|"result tables<br/>(each date added; a re-run replaces it)"| dash
  LIVE -->|"request logs"| dash

  style SETUP fill:#ffffff,stroke:#1f5fbf,stroke-width:2px
  style DAILY fill:#ffffff,stroke:#2e7d32,stroke-width:2px
  style LIVE fill:#ffffff,stroke:#c55a11,stroke-width:2px
```

</details>

Only the app calls the endpoints, so only live requests show up in the request-log tables. The
app comes only with the `full` target ([Layout](#layout)).

## Layout

| Path | What it is |
|---|---|
| `databricks.yml` | Bundle `biosignals-ecg12-afib`: variables, targets `no_app` (jobs + dashboard) and `full` (+ the app) |
| `deploy.sh` | Full install from a laptop, target `full` ([What deploy.sh does](#what-deploysh-does)) |
| `remove-run-history.sh` | Previews by default; deletes only with `--delete`: this copy's run history (its MLflow experiment) in a full teardown ([Teardown](teardown.md#full-teardown)) |
| `resources/` | `ecg12_afib_setup.job.yml`, `ecg12_afib_daily.job.yml` (the jobs), `ecg12_afib.dashboard.yml` (the dashboard) |
| `workflow/` | Notebooks `00_`–`08_` (below), which import `common` |
| `common/` | Shared code, single source of truth. `config.py` holds the names, settings and validation thresholds; the other modules hold the signal generator, the training data and loop, evaluation and plots, the synthetic patient record, scoring, Delta writes and the schema-ownership check, the MLflow experiment, and the deployment-path check. Each module's docstring says what it holds |
| `dashboards/` | `ecg12_afib.lvdash.json` (the dashboard the bundle deploys) and `build_ecg_demo_dashboard.py`, which generates it |
| `app/` | APX app: a React user interface (UI) and a FastAPI backend, with a checked copy of part of `common/`. Build with `app/build_from_lockfiles.sh`, see [`app/README.md`](../app/README.md) |
| `dev/` | Developer tools, not deployed: signal-variety checks and optional local tests ([Tests](../dev/tests/README.md), [`dev/README.md`](../dev/README.md)) |

## Notebooks and jobs

| Notebook | Job → task | Writes | Compute |
|---|---|---|---|
| `00_overview` | — | Docs: the whole flow on one page, the 12-lead legend | — |
| `01_generate_training_data` | SETUP → `generate_training_data` | the schema if needed; `ecg12_afib_deployment` ([the owner](#safeguards-between-deployments)); `training_data_12l` (`train` 600 / `val` 200 / `holdout` 200 ECGs by default) + sample plots | standard serverless, environment 6 |
| `02_train_arr_model` | SETUP → `train_arr_model` (after 01) | MLflow run in the `mlflow_experiment` experiment; new version of `bio_ecg12_arr` → `@challenger` | serverless GPU (A10, AI v6) |
| `03_train_afib_model` | SETUP → `train_afib_model` (after 01, parallel with 02) | MLflow run in the same experiment; new version of `bio_ecg12_afib` → `@challenger` | serverless GPU (A10, AI v6) |
| `04_validate_and_promote` | SETUP → `validate_and_promote` (after 02 + 03) | gate run with hold-out metrics + evaluation artifacts; both pass → `@champion`, else the task fails ([Model lifecycle](model-lifecycle.md)) | serverless GPU (A10, AI v6) |
| `05_serve_endpoints` | SETUP → `serve_endpoints` (after 04) | endpoints `<endpoint_prefix>_arr`, `<endpoint_prefix>_afib` at `@champion` + inference tables `<model>_payload` + AI Gateway (legacy) usage tracking; tags each endpoint `deployment` | standard serverless, environment 6 |
| `06_generate_batch_data` | DAILY → `simulate_incoming_batch` | `batch_data_12l_<YYYYMMDD>`: simulated incoming data, not real ingestion + sample plot | standard serverless, environment 6 |
| `07_arr_triage` | DAILY → `arr_triage` (after 06) | `arr_triaged_12l_<YYYYMMDD>` and that date's rows of `arr_triage_history_12l` | standard serverless, environment 6 |
| `08_afib_classify` | DAILY → `afib_classify` (after 07) | that date's rows of `dailyOrweekly_arr_afib_inference_12l` | standard serverless, environment 6 |

**Notebook parameters** (when you run a notebook by hand, type them into its widgets):

- Every notebook: `catalog_name` (required) and `schema_name` (default `biosignals`), letters,
  digits and underscores only.
- DAILY notebooks: `run_date`.
- First task of each job (`01_`, `06_`): `deployment_id`, which both jobs pass as
  `<workspace id>:<bundle root path>`; by hand, copy it from `ecg12_afib_deployment`.
- `02_`, `03_`, `04_`: `mlflow_experiment`, the experiment path (e.g.
  `/Users/<you>/mlflow_experiments/biosignals/biosignals-ecg12-afib-no_app-biosignals`).
- Notebooks also run one at a time from a Git folder ([Databricks Git folders](https://docs.databricks.com/aws/en/repos/)),
  in a schema of their own ([One schema per deployment](configuration.md#one-schema-per-deployment)).

**Running the jobs.** Run SETUP first (and again to retrain); DAILY needs its champion models.
DAILY has a paused 06:00 UTC (Coordinated Universal Time) schedule and one `run_date` job parameter
(default `{{job.start_time.iso_date}}`); set `run_date=YYYY-MM-DD` to backfill a day. Re-running a
date replaces that date's rows and never duplicates them (`common/uc_io.py`).

## Batch path vs live path

### Batch path

The DAILY job's `07_` and `08_` load the exact `champion` version with `mlflow.pyfunc.load_model`,
score the day's roughly 100 ECGs on the job's driver and record the version on every row
(`arr_model_info` / `afib_model_info`). They never call the endpoints, so their results are never in
the `*_payload` tables.

**Why the registered models, not the endpoints:** one load scores the whole day with only the
job's own compute, with no wait for an endpoint to wake from scale-to-zero. The endpoints are for
the live path, where someone waits for one answer per ECG ([Cost](deploy.md#cost)).

### Live path

Each *Triage → Classify* in the app sends one ECG to the triage endpoint (`<endpoint_prefix>_arr`)
and, when flagged, to the classify endpoint (`<endpoint_prefix>_afib`).

**Request logs.** AI Gateway (legacy) logs the requests and responses to `bio_ecg12_arr_payload` /
`bio_ecg12_afib_payload`. SETUP's `05_` turns it on with one call per endpoint to the Databricks SDK
for Python's
[`serving_endpoints.put_ai_gateway`](https://databricks-sdk-py.readthedocs.io/en/latest/workspace/serving/serving_endpoints.html#databricks.sdk.service.serving.ServingEndpointsExt.put_ai_gateway)
(inference table and usage tracking). The docs say "rows are typically available within seconds" for CPU
custom-model endpoints such as these; in our tests rows arrived 20 to 60 minutes after a request
([Log requests and responses for serving endpoints (legacy)](https://docs.databricks.com/aws/en/ai-gateway/inference-tables-serving-endpoints)).
A request or response over 1 MiB (mebibyte) is "logged as `null`", and failed requests may not be logged. One
12-lead ECG is about 650 KB (kilobytes) of JSON, so every request sends one ECG.

**Patient data.** Each logged request holds the whole ECG, and its response the scores, and anyone
in `viewer_group` (default `users`) can use the app, which calls the endpoints with the app's own
access: fine for this synthetic data. If you adapt the
project to real data, treat the two payload tables as patient data: limit who can `SELECT` them,
and narrow `viewer_group`.

**Usage tracking** is on too: records land in `system.serving.endpoint_usage`, which only account
admins can query unless one grants access.

### Scale-to-zero and the app

Both endpoints scale to zero when idle
([scale to zero](https://docs.databricks.com/aws/en/machine-learning/model-serving/create-manage-serving-endpoints#configure-the-served-entities);
Databricks doesn't recommend it for production:
[Optimize Model Serving endpoints for production](https://docs.databricks.com/aws/en/machine-learning/model-serving/production-optimization)).
Waking one took 89 s and 130 s when this demo was tested,
and about 3.5 to 5 minutes in other tests. So the app gives each endpoint call 30 s
(`SERVING_TIMEOUT_S`, `common/config.py`), then answers "waking up from scale-to-zero, try again";
*Triage → Classify* has its own 80 s limit, a Cancel button and Retry. While the Live tab is visible it sends a warm-up ping every `WARMUP_INTERVAL_S` (600 s) and
shows a ready / waking / cold / error chip per endpoint. Each ping adds one row with
`client_request_id = app-warmup` to each payload table, which the dashboard counts separately.
Details: [`app/README.md`](../app/README.md).

### Express deployment

On AWS and Azure, Model Serving starts these endpoints without building a container image, and
`05_` tags each endpoint with the path it took: [Express deployment](express-deployment.md).

## What deploy.sh does

`deploy.sh` ([Path 2](deploy.md#path-2-everything-including-the-app)) deploys the
`full` target from your computer and stops at the first step that fails, with the reason. The
comment at the top of `deploy.sh` describes every step.

| Step | What it does |
|---|---|
| 0 | Checks its flags |
| 1 | Checks the prerequisites, the profile and (unless skipped) access to the embedding setting |
| 2 | Builds the app |
| 3 | Validates and plans the bundle, and checks every resolved value |
| 4 | Deploys the bundle (jobs, dashboard, app) |
| 5 | Runs the SETUP job (and, with `--run-daily`, the DAILY job) |
| 6 | With `--run-daily`, publishes the dashboard again so its Ask Genie works |
| 7 | Grants the app `CAN_QUERY` on both endpoints |
| 8 | Starts the app |
| 9 | Adds the app's domain to the dashboard-embedding allowlist |

### Each step in detail

#### 0. Flags (before any step)

A flag with no value stops it (`--catalog needs a value`); a flag value the jobs would refuse stops
it before the app is built.

#### 1. Prerequisites and profile

Checks the tools, the profile (including a `workspace_id` line that must match its `host`) and,
unless `--skip-embed-allowlist`, access to the embedding setting step 9 changes.

#### 2. Build the app

`app/build_from_lockfiles.sh` (see [`app/README.md`](../app/README.md)).

#### 3. Validate and plan

Runs `databricks bundle validate --strict -t full`, checks every resolved value, wherever it was
set (and warns, without stopping, when `embed_credentials` is `true` and `viewer_group` is `users`:
[Dashboard](dashboard.md)), then runs `databricks bundle plan -t full` and prints what the deploy will do. A plan that only
creates, or updates with the jobs' own schema and endpoint prefix, goes on. One that deletes or
replaces something already deployed, or moves the jobs to another schema or endpoint prefix, asks
`Continue? [y/N]`; `--yes` answers yes, and without a terminal to ask (CI, an agent) the script
stops.
`lineage mismatch in state files` here means this folder was deployed to another workspace: use a
fresh clone or delete `.databricks/bundle/full/`.

#### 4. Deploy

`databricks bundle deploy -t full`, with `viewer_group` granted `CAN_READ` on the dashboard and
`CAN_USE` on the app.

#### 5. SETUP (and DAILY)

Runs the SETUP job and waits for it; `--run-daily` then also runs the DAILY job once.

#### 6. Publish the dashboard again (with `--run-daily`)

Publishes the dashboard so Ask Genie sees the new tables ([Dashboard](dashboard.md), Ask Genie).
Without `--run-daily`, or if the publish fails (only a warning), it prints the command to run.

#### 7. Endpoint grants

Grants the app's service principal `CAN_QUERY` on both endpoints. They exist only after the SETUP
job, so they cannot be app resources of the first deploy.

#### 8. Start the app

`databricks bundle run ecg12_afib_app` deploys the built source with its environment.

#### 9. Embedding allowlist (needs a workspace admin)

Adds the app's domain to the dashboard-embedding allowlist; `--skip-embed-allowlist` skips it and
prints the domain an admin must add. If the dashboard does not show in the app, an admin adds the
domain by hand (Settings > Security > Embed dashboards;
[Manage dashboard and Genie Agent embedding](https://docs.databricks.com/aws/en/ai-bi/admin/embed)).

## Safeguards between deployments

How the jobs enforce [One schema per deployment](configuration.md#one-schema-per-deployment)
(the rule and the errors you see are there).

### Who owns the schema

On its first run, SETUP's `01_` records this deployment as the schema's owner in the one-row table
`ecg12_afib_deployment` (`common/uc_io.py`). The first task of SETUP and of DAILY (`06_`) stops
before writing anything when that table names another deployment; DAILY also stops when no
deployment owns the schema yet. A deployment's identity is the `deployment_id` job parameter,
`<workspace id>:<bundle root path>`. A table, rather than a schema property or tag, needs no more
than the `CREATE TABLE` the jobs already have.

**Upgrading a deployment made before this check existed:** its next DAILY run stops with "… has no
ecg12_afib_deployment table". Run SETUP once (or re-run `deploy.sh`) to record the owner. If two
deployments already share the schema, the first to run SETUP becomes its owner; move the other to a
schema of its own.

### Serving endpoints of another deployment

Endpoint names are workspace-wide, so they come from `endpoint_prefix`. Before changing either
endpoint, `05_` checks that each one serves only this deployment's `<catalog>.<schema>.<model>`; if
not, or if it cannot tell, SETUP stops with "Serving endpoint … already exists and serves …" (or
says it could not tell), having changed neither. It assumes one writer at a time: don't run two
SETUP jobs on the same endpoints at once (`workflow/05_serve_endpoints.py`).

## Expiry tag on the serving endpoints

The bundle's `presets.tags` tags only bundle resources, the two jobs
([Expiry tag](configuration.md#expiry-tag-removeafter)). `05_` creates the endpoints through the SDK
(software development kit), so the job passes it `remove_after` and `05_` tags both endpoints
`removeAfter=<date>`. It stops, before changing any endpoint, on a value other than `YYYY-MM-DD`.
With the default empty value it leaves an earlier tag as it is (delete it in the endpoint's
settings, or run SETUP with a new date). A tag call that fails only warns, with the tag to add by
hand.
