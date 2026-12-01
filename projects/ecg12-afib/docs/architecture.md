# How it works: workflows, folders and scoring paths

[← ecg12-afib README](../README.md)

## Sketch

Two Lakeflow jobs (workflows) feed one app and one dashboard. Every table and model sits in your
Unity Catalog catalog and schema, which belongs to this one deployment (see
[One schema per deployment](configuration.md#one-schema-per-deployment)).

```mermaid
%%{init: {'theme':'neutral'}}%%
flowchart LR
  subgraph SETUP["SETUP job (run first, and again to retrain)"]
    direction TB
    g1["01 generate training data"] --> td[("training_data_12l<br/>train / val / holdout")]
    td --> t1["02 train ARR model"] & t2["03 train AFib model"]
    t1 & t2 -->|"@challenger"| v["04 validate on holdout<br/>both pass or neither"]
    v -->|"@champion"| s["05 serve endpoints"]
  end
  subgraph DAILY["DAILY job (paused schedule)"]
    direction TB
    g2["06 simulate incoming batch"] --> bd[("batch_data_12l_&lt;date&gt;")]
    bd --> a["07 ARR triage"] --> ah[("arr_triage_history_12l")]
    a --> c["08 AFib classify (flagged only)"] --> inf[("dailyOrweekly_arr_afib_inference_12l")]
  end
  s --> ep["Serving endpoints<br/>&lt;prefix&gt;_arr, &lt;prefix&gt;_afib"]
  ep --> pay[("&lt;model&gt;_payload<br/>request logs")]
  app["Databricks App<br/>live triage"] -->|"each ECG"| ep
  v -.->|"@champion models"| a & c
  ah & inf --> dash["AI/BI dashboard"]
  pay --> dash
  dash -.->|"embedded"| app
```

The batch path loads the `@champion` models and scores on the job's driver; only the app calls
the endpoints, so live requests show up in the request-log tables and batch scoring does not.

## Layout

| Path | What it is |
|---|---|
| `databricks.yml` | Bundle `biosignals-ecg12-afib`: variables, targets `no_app` (jobs + dashboard) and `full` (+ the app) |
| `deploy.sh` | Full install from a laptop (target `full`): build, validate, deploy, SETUP run, permissions, app start, embedding allowlist ([What deploy.sh does](#what-deploysh-does)) |
| `resources/` | `ecg12_afib_setup.job.yml`, `ecg12_afib_daily.job.yml` (the jobs), `ecg12_afib.dashboard.yml` (the dashboard) |
| `workflow/` | Notebooks `00_`–`08_` (below). Each puts `..` on `sys.path` and imports `common` |
| `common/` | Shared code, single source of truth: `config.py` (names, `N_LEADS = 12`, aliases, training split + settings, validation thresholds, run date, the catalog/schema name check, the deployment identity, the MLflow experiment path check), `ecg_signal_gen.py` (12-lead generator), `training_data.py` (the persisted training dataset), `training.py` (PyTorch training loop, layer table), `evaluation.py` (metrics, the gate's threshold check, confusion counts, ROC / precision-recall curves, per-class table), `eval_plots.py` (the gate's evaluation figures), `ecg_plots.py` (sample-signal plots), `patient_info.py` (synthetic patient record), `scoring.py` (alias → version, driver-side scoring), `uc_io.py` (re-run-safe Delta writes, Delta versions, the schema-ownership record and check), `tracking.py` (the SETUP job's MLflow experiment, with its folder, made active), `deployment_path.py` (express or container image build, from a served model's build log and the endpoint's events) |
| `dashboards/` | `ecg12_afib.lvdash.json` (the dashboard the bundle deploys) and `build_ecg_demo_dashboard.py`, which generates it |
| `app/` | APX app (React UI + FastAPI backend). `backend/common/` is a byte-identical copy of `common/{__init__,config,ecg_signal_gen,patient_info}.py`; the build fails if it drifts. Build with `app/build_from_lockfiles.sh`, see [`app/README.md`](../app/README.md) |
| `dev/` | Developer tools, not deployed (excluded from bundle sync, outside the app wheel): `signal_variety/` checks how varied and how separable the generator's ECGs are; `tests/` holds optional local checks (see [Tests](../dev/tests/README.md)); see [`dev/README.md`](../dev/README.md) |

## Notebooks and jobs

| Notebook | Job → task | Writes | Compute |
|---|---|---|---|
| `00_overview` | — | Docs: the whole flow on one page, the 12-lead legend | — |
| `01_generate_training_data` | SETUP → `generate_training_data` | the schema if it does not exist; on the first run `ecg12_afib_deployment` (this deployment owns the schema; stops first if another one does); `training_data_12l` (`train` 600 / `val` 200 / `holdout` 200 ECGs by default) + sample plots | standard serverless, environment 6 |
| `02_train_arr_model` | SETUP → `train_arr_model` (after 01) | MLflow run in the `mlflow_experiment` experiment (incl. the layer table); new version of `bio_ecg12_arr` → `@challenger` | serverless GPU (A10, AI v6) |
| `03_train_afib_model` | SETUP → `train_afib_model` (after 01, parallel with 02) | MLflow run in the `mlflow_experiment` experiment (incl. the layer table); new version of `bio_ecg12_afib` → `@challenger` | serverless GPU (A10, AI v6) |
| `04_validate_and_promote` | SETUP → `validate_and_promote` (after 02 + 03) | gate run (same experiment) with hold-out metrics + evaluation artifacts; both pass → `@champion` moves to the challengers, else the task fails | serverless GPU (A10, AI v6) |
| `05_serve_endpoints` | SETUP → `serve_endpoints` (after 04) | endpoints `<endpoint_prefix>_arr`, `<endpoint_prefix>_afib` at `@champion` (stops if one already serves another deployment's model) + inference tables `<model>_payload` + AI Gateway usage tracking; prints each endpoint's deployment path and tags it `deployment` | standard serverless, environment 6 |
| `06_generate_batch_data` | DAILY → `simulate_incoming_batch` | (stops first unless `ecg12_afib_deployment` names this deployment) `batch_data_12l_<YYYYMMDD>`: simulated incoming data, not real ingestion (acquisition times spread over the clinic day) + sample plot | standard serverless, environment 6 |
| `07_arr_triage` | DAILY → `arr_triage` (after 06) | `arr_triaged_12l_<YYYYMMDD>` and that date's rows of `arr_triage_history_12l` (scored on the driver) | standard serverless, environment 6 |
| `08_afib_classify` | DAILY → `afib_classify` (after 07) | that date's rows of `dailyOrweekly_arr_afib_inference_12l` (scored on the driver) | standard serverless, environment 6 |

Every notebook takes `catalog_name` (required: the jobs pass the bundle's `catalog` variable; when
you run a notebook by hand, type it into the widget) and `schema_name` (default `biosignals`); both
must be letters, digits and underscores. The DAILY notebooks also take `run_date`. The first task
of each job (`01_`, `06_`) also takes `deployment_id`, which both jobs pass as
`<workspace id>:<bundle root path>`; by hand, copy it from `ecg12_afib_deployment`. `02_`, `03_` and
`04_` also take `mlflow_experiment`; by hand, type the experiment path into it (e.g.
`/Users/<you>/mlflow_experiments/biosignals/biosignals-ecg12-afib`). The notebooks also run one at
a time from a Git folder: they find `common/` one folder up. Run them by hand in a schema of their
own ([One schema per deployment](configuration.md#one-schema-per-deployment)).

Run SETUP first (and again to retrain); DAILY needs its champion models. The DAILY job has a paused
06:00 UTC schedule and one `run_date` job parameter (default `{{job.start_time.iso_date}}`) that
every task reads; set `run_date=YYYY-MM-DD` to backfill a day. Re-running a date gives the same
rows and never duplicates them: per-date tables are overwritten, and the accumulating tables
(`arr_triage_history_12l`, `dailyOrweekly_arr_afib_inference_12l`) get that date's rows replaced
in one Delta transaction; `uc_io.write_date_slice` refuses any existing table without
`batch_date`.

## Batch path vs live path

- **Batch** (DAILY job): `07_` / `08_` resolve `champion` to a concrete version, load exactly that
  version with `mlflow.pyfunc.load_model` and score the day's roughly 100 ECGs on the job's driver
  (`scoring.score_driver_side`, as the gate does), recording the version in `arr_model_info` /
  `afib_model_info`. The endpoints are not called. Results: `arr_triaged_12l_<date>`,
  `arr_triage_history_12l`, `dailyOrweekly_arr_afib_inference_12l`.
- **Live** (the app): each *Triage → Classify* sends one ECG to the triage endpoint
  (`<endpoint_prefix>_arr`) and, when flagged, to the classify endpoint (`<endpoint_prefix>_afib`);
  AI Gateway logs the requests and responses to `bio_ecg12_arr_payload` /
  `bio_ecg12_afib_payload`, with a delay: the docs say that for CPU custom-model endpoints such as
  these the table is a view over a telemetry table and "rows are typically available within
  seconds" (the "within 1 hour" best-effort delivery is for Foundation Model API, external-model and
  agent endpoints), but in the tested deployments rows arrived 20 to 60 minutes after a request
  (in the tested AWS deployment the `_payload` tables were plain Delta tables, not that view;
  checked 2026-11-24). The docs also list gaps: a request or response over 1 MiB is
  "logged as `null`", and for custom model endpoints "logs may not be recorded for any 4xx or 5xx
  errors"
  ([inference tables for serving endpoints](https://docs.databricks.com/aws/en/ai-gateway/inference-tables-serving-endpoints)). One 12-lead
  ECG is about 650 KB of JSON, inside that 1 MiB logging limit; a request above 1 MiB is served but
  logged with `MAX_REQUEST_SIZE_EXCEEDED` and a null payload, so `05_`'s smoke test and the app's
  warm-up pings also send one ECG per request. So the app itself writes no table, but the tables
  hold the ECGs from logged requests: each logged request holds the whole ECG, and its response
  the scores. Anyone in `viewer_group` (default `users`) can use
  the app and so add rows. That is fine for this synthetic data; if you adapt the project to real
  data, treat the two payload tables as patient data (limit who can `SELECT` them, and narrow
  `viewer_group`).
  AI Gateway usage tracking is on as well: usage records for the endpoints' requests land in the
  system table `system.serving.endpoint_usage`, which only account admins can query unless one grants access.

**Scale-to-zero and the app.** Both endpoints scale to zero when idle, and waking one took 89 s and
130 s when this demo was tested. So every endpoint call from the app is bounded by
`SERVING_TIMEOUT_S` (30 s, `common/config.py`; the databricks-sdk `http_timeout_seconds` and
`retry_timeout_seconds` of the app's serving client): a call that hits it returns HTTP 503 with a
"waking up from scale-to-zero, try again" message instead of hanging; a rate-limited call returns
429 and any other endpoint error 502, each with the endpoint and a message the UI shows. The UI gives
*Triage → Classify* its own limit of 80 s (two bounded calls plus a margin), a Cancel button and
Retry. While the Live tab is visible it calls `POST /api/warmup` on load, again right away while an
endpoint is still cold, then every `WARMUP_INTERVAL_S` (600 s, inside the endpoints' idle window),
stops while the page is hidden, and shows a ready / waking / cold / error chip per endpoint. Each
warm-up ping is one single-ECG request per endpoint with `client_request_id = app-warmup`
(`WARMUP_REQUEST_ID`), so it is one row in that endpoint's payload table, which the dashboard leaves
out of its live tiles and counts separately. The pings use only the app's `CAN_QUERY` grant.

**Express deployment (faster endpoint updates).** Model Serving has a faster way to start a custom
model, [express deployment](https://docs.databricks.com/aws/en/machine-learning/model-serving/express-deployments):
for an eligible model it prepares the model's Python environment once and reuses it, instead of
building a new container image every time an endpoint is created or updated. On AWS and Azure it is
automatic; there is nothing to switch on. In the docs' terms, a model is eligible when it was logged
with MLflow from Databricks compute and its recorded runtime, Python version and dependencies are
compatible with the serving compute; what can prevent it includes Git, URL, editable or
package-index entries in its pip requirements, CUDA-tagged versions, a Conda-only environment and
PySpark (exact pins are required only for torch packages on a GPU endpoint; these endpoints are
CPU). This project avoids all of those, though we have not tested which part of its setup express
needed. The notebooks that log, load or serve the models
run one MLflow version, 3.18 (it records the serverless environment version with the model), and
each installs it: `02_` to `04_` over the 3.13 that the AI Runtime environment 6 (AI v6) ships, and
`05_`, `07_` and `08_` over the 3.12 that standard serverless environment 6 ships (`07_` and
`08_` also install the models' torch 2.11.0, which environment 6 does not ship: its CPU build, on a
`%pip` line of its own from PyTorch's CPU-only index, since PyPI's torch 2.11.0 for Linux is the CUDA
build and brings about 20 nvidia / CUDA packages and triton a CPU task never uses; that index is in
those notebooks' install only, not in the models' requirements, so it does not affect express
deployment; a workspace whose serverless compute cannot reach `download.pytorch.org` needs that
`--index-url=...` removed). No notebook
installs a package version below the one its environment ships: an older databricks-sdk or protobuf
than the environment's stops the Python kernel from restarting. And `02_` and `03_` log
each model with an explicit list, `MODEL_PIP_REQUIREMENTS` in `common/config.py`: only mlflow,
cloudpickle, numpy, pandas and torch, each at the exact version of the training environment (the
model is pickled there and must load with the same versions; torch 2.11.0 without the environment's
`+cu130` CUDA tag), instead of the list MLflow would work out from the notebook session. The first
deployment of a model can still take longer while its environment is prepared. To see which path an
endpoint took, read its events after a create or update (`databricks api get
/api/2.0/serving-endpoints/<name>/events`): a *Container image creation* event means
the standard path (when this demo was tested on that path, the image build took about 15 of the 21
minutes an endpoint took to become ready); with express deployment that event is absent and
*Model artifact preparation* events take its place. `05_` does that check itself once both endpoints
are ready (`common/deployment_path.py`, from the served model's build log and the endpoint's
events): it prints one line per endpoint, such as `bio_ecg12_arr-2: EXPRESS deployment (environment
prepared in 4m00s; no container image build)`, and tags the endpoint `deployment` = `express`,
`standard` or `unknown`. Only a finished build names the path: "Model artifact preparation
completed successfully" for express, "Container image creation finished successfully" for standard;
one that started and has not finished is `unknown`, also when an earlier attempt's build of the same
kind finished (a completion counts only at or after the latest start). An update that keeps a served model reuses its
prepared environment and adds no new events; its build log then still began "This environment was
prepared ahead of time by express deployment" in our tests, which counts as express. `unknown`
means the build log or the events could not be read (an API error, a timeout, an unexpected
response), a build had not finished, or they named neither path, not that express was not used.
Both reads are needed: we assume (no Databricks page says so) that express which falls back to an
image build may still have written an express line to the build log, so a container image build,
which shows only in the events, wins, and an express build log without readable events is
`unknown`, not `express`.
Each of those events carries the config version of its update, and only the served model's latest
preparation or image build counts: an image built by an earlier, failed attempt does not make a
later express preparation `standard`. When no event carries a config version, the timestamps
decide: the latest start of a preparation or image build, and what follows it, counts. When the
events cannot say which came last (both kinds under one reused config version, a config version on
some events only, or, without config versions, a missing timestamp or two kinds of build starting
at the same time), the path is `unknown`. Anything but `express` is a printed warning, not a failed
task, because eligibility is Model Serving's decision and the endpoint serves either way.
In the Serving UI the build log is under the endpoint's **Logs > Build logs** (pick the served
model). Tested end to end on AWS and on Azure, with both endpoints on the express path; on Google
Cloud the express deployment page still requires `env_pack`, which this project doesn't use, so
expect the standard path there (not yet tested). More, including what to do when an endpoint falls
back to the standard path: [Express deployment](express-deployment.md).

## What deploy.sh does

`deploy.sh` is Path 2 in [deploy.md](deploy.md#path-2-everything-including-the-app-from-the-cli): it
deploys the `full` target from your computer, and stops with an error at the first step that
fails. Before any step it checks that every flag that takes a value has one (`--catalog` with
nothing after it, or followed by another flag, stops it with `--catalog needs a value`), and checks
the values given as flags (`--catalog`, `--schema`, `--warehouse-id`, `--endpoint-prefix`,
`--mlflow-experiment`, `--embed-credentials`, `--remove-after`) the same way step 3 checks the
resolved values, so a value the jobs would refuse stops it before the app is built.

1. Checks the prerequisites and that the profile authenticates. If the profile has a
   `workspace_id` line, it checks that this is the workspace its `host` connects to (otherwise
   step 6's `bundle summary` fails with `workspace_id ... does not match the connected
   workspace`; the script runs that same check on an empty bundle and stops with what to change in
   the profile). Unless `--skip-embed-allowlist` is given, it also checks that it can read the
   dashboard-embedding settings step 9 changes (a workspace admin setting), so a caller who cannot
   learns it before anything is built or deployed.
2. Builds the app (`app/build_from_lockfiles.sh`, see [`app/README.md`](../app/README.md)).
3. Runs `databricks bundle validate --strict -t full`, which resolves every variable (the flags,
   then `BUNDLE_VAR_<name>`, then `.databricks/bundle/full/variable-overrides.json`, then the
   defaults) and fails when `catalog` or `warehouse_id` has no value. It runs after the build: for
   the `full` target, validate and plan stop with `stat app/.build: no such file or directory`
   until the build has written it. The script reads every value it uses from that result, so its
   checks and lookups (the endpoint names, the app name, the catalog and schema) always match what
   the bundle deploys. It checks those values (catalog and schema: letters, digits and underscores;
   the warehouse id, the endpoint prefix, the MLflow experiment, `embed_credentials`,
   `remove_after`) before anything is deployed, so a value from `BUNDLE_VAR_<name>` or the
   overrides file is checked too. Then `databricks bundle plan -t full` prints what the deploy will
   add, change or delete. If `plan` fails (for example `lineage mismatch in state files`, when this
   folder was deployed to another workspace before), the script stops here with a hint to use a
   fresh clone or delete `.databricks/bundle/full/`.
4. Runs `databricks bundle deploy -t full`: the jobs, the dashboard and the app, with
   `viewer_group` granted `CAN_READ` on the dashboard and `CAN_USE` on the app.
5. Runs the SETUP job and waits for it (`--run-daily` then also runs the DAILY job once).
6. With `--run-daily`, publishes the dashboard once more (`databricks lakeview publish`, with the
   dashboard id from `bundle summary`, and the resolved `warehouse_id` and `embed_credentials` sent
   as one JSON body, so `false` is always sent), so its Ask Genie sees the tables SETUP and DAILY
   created ([Dashboard](dashboard.md), Ask Genie). It comes right after DAILY, before the app's
   steps, so a failure in one of those cannot skip it. Without `--run-daily` it prints that command
   (again at the end) to run once DAILY has run. A failed publish only warns, with the command to
   run by hand; that command, and the `bundle summary` command it gives for the dashboard id, use
   the script's own bundle arguments (`--var` included).
7. Grants the app's service principal `CAN_QUERY` on both endpoints (they exist only after the
   SETUP job, so they cannot be app resources of the first deploy).
8. Starts the app (`databricks bundle run ecg12_afib_app`), which deploys the built source with
   its environment, including the dashboard and DAILY job ids.
9. Adds the app's domain to the dashboard-embedding allowlist (needs a workspace admin;
   `--skip-embed-allowlist` skips it and prints the domain an admin must add). It reads the list
   with its etag (the setting's version) and writes back that list plus the domain with the same
   etag, so if another admin changes the list in between, the write is refused instead of dropping
   their entry; the script then reads again and retries, and finally checks the domain is there.
   **Caveat:** a setting that has never been written has no etag, so two first-ever writes at the
   same moment can still overwrite each other (the later one wins); if the dashboard does not show
   in the app, an admin adds the domain by hand (Settings > Security > Embed dashboards).

## Safeguards between deployments

The rule, and the errors you see, are in [One schema per deployment](configuration.md#one-schema-per-deployment).
This is how the jobs enforce it.

### Who owns the schema

The SETUP job's first task (`01_`) records this deployment as the schema's owner in the one-row
table `ecg12_afib_deployment`, on its first run. The first task of SETUP and of DAILY (`06_`) then
checks that table before writing anything and stops when it names another deployment; DAILY also
stops when no deployment owns the schema yet (run SETUP first). A deployment's identity is the
`deployment_id` job parameter, `<workspace id>:<bundle root path>`; the root path is the bundle's
folder in the workspace (`/Workspace/Users/<you>/.bundle/biosignals-ecg12-afib/<target>` in
development mode).

**Upgrading a deployment made before this check existed:** its schema has no
`ecg12_afib_deployment` table yet, so after you deploy the new version its next DAILY run stops,
by design, with "… has no ecg12_afib_deployment table, so no deployment owns it yet: run this
deployment's SETUP job first". Run the SETUP job once (or re-run `deploy.sh`, whose step 5 runs
it): its first task records this deployment as the owner, and DAILY runs again from then on. If two
deployments already share the schema, the first one to run SETUP becomes its owner; move the other
one to a schema of its own.

**Why a table, not a schema property or tag:** setting a schema property
(`ALTER SCHEMA … SET DBPROPERTIES`) needs ownership of the schema or `MANAGE` on it, more than the
`CREATE TABLE` the jobs already need; a workspace tag policy can restrict tag keys and values; and
the table is only ever created, never replaced, so a second deployment cannot overwrite it.

### Serving endpoints of another deployment

The serving endpoints are the one workspace-wide name, so they come from `endpoint_prefix`.
**`05_` never takes over another deployment's endpoint:** before updating an existing endpoint of
the same name it checks what the endpoint serves, and if that is anything but this deployment's
`<catalog>.<schema>.<model>` the SETUP job stops with "Serving endpoint … already exists and
serves … Set the bundle variable endpoint_prefix to a unique value", having changed neither
endpoint. The check is fail-safe: the endpoint's current config must be readable and serve only
this deployment's model, and a pending config it has must name only that model too. If anything is
unknown (no current config, a config that lists no served model, a model name the API left out),
it stops the same way but says it could not tell which model the endpoint serves (missing data is
not taken for another deployment's endpoint, nor for this one's). It checks both endpoints before
changing either, and again on the read of the endpoint that its update is sent from. That narrows
the window between the check and the update but does not close it, so it still assumes one writer
at a time: one SETUP run or one person updating these endpoints.

## Expiry tag on the serving endpoints

The bundle's `presets.tags` puts the `removeAfter` tag only on bundle resources (here the two
jobs; see [Expiry tag](configuration.md#expiry-tag-removeafter)). The SETUP job's `05_` creates the
serving endpoints through the SDK, not the bundle, so the job passes the date to it as the
parameter `remove_after`, and `05_` tags both endpoints `removeAfter=<date>`. It checks the format
first and stops, before changing any endpoint, on anything but `YYYY-MM-DD`. With the default empty
value it adds no tag and leaves one set by an earlier run as it is (delete that one in the
endpoint's settings, or run SETUP with a new date). If the tag call fails (no permission to tag
the endpoint, a tag policy refusing the value), `05_` prints a warning with the tag to add by hand
and goes on, as for its `deployment` tag: the endpoints serve either way, but cleanup automation
will not see a tag that was not set.
