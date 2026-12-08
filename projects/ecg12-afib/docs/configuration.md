# Configuration

[← ecg12-afib README](../README.md)

Settings are bundle variables (`databricks.yml`). Pass them as `--var name=value` on every bundle
command, export `BUNDLE_VAR_<name>`, or set them once in a file (below). How to deploy:
[deploy.md](deploy.md).

| Variable | Required | Default | Used for |
|---|---|---|---|
| `catalog` | **yes** | — | Unity Catalog catalog of every table, model and inference table (jobs: `catalog_name`; dashboard: `dataset_catalog`; app: `ECG_DEMO_REACT_CATALOG`). Letters, digits and underscores only |
| `warehouse_id` | **yes** | — | SQL (Structured Query Language) warehouse the dashboard runs on |
| `schema` | no | `biosignals` | Unity Catalog schema (jobs: `schema_name`; dashboard: `dataset_schema`; app: `ECG_DEMO_REACT_UC_SCHEMA`); `01_` creates it if needed. Letters, digits and underscores only. **One schema per deployment** (below) |
| `endpoint_prefix` | no | `bio_ecg12` | Prefix of the two serving endpoints, `<endpoint_prefix>_arr` and `<endpoint_prefix>_afib` (letters, digits, `_`, `-`; SETUP job: `endpoint_prefix`; app: `ECG_DEMO_REACT_ENDPOINT_PREFIX`). Endpoint names are workspace-wide: use a value no other deployment in your workspace uses |
| `mlflow_experiment` | no | `/Users/<deployer>/mlflow_experiments/biosignals/biosignals-ecg12-afib-<target>-<schema>` | MLflow experiment (absolute workspace path) of every SETUP-job run: training (`02_`, `03_`) and the validation gate (`04_`) (SETUP job: `mlflow_experiment`). Outlives `bundle destroy`; [Where the MLflow runs go](#where-the-mlflow-runs-go) |
| `app_name` | no | `ecg12-demo` | Name of the Databricks App (`full` target). Lowercase letters, digits and hyphens, at most 30 characters. Override it if that name is already taken in your workspace (app names are workspace-wide). Changing it on a deployed `full` target deletes the old app and creates a new one, with a new address ([Redeploying after a change](adapt.md#redeploying-after-a-change)) |
| `viewer_group` | no | `users` | Group granted `CAN_READ` on the dashboard and `CAN_USE` on the app. Its members use the app with the app's own access, not their own. The default is every workspace user: fine for this synthetic demo, and `deploy.sh` warns about it. **In a shared workspace or with real data, set a narrower group** ([Dashboard](dashboard.md)) |
| `embed_credentials` | no | `true` | `true`: the published dashboard runs every viewer's queries with the deploying identity's credentials (fine for this synthetic data only). **Set `false` if you adapt the project to real data**, and grant the viewers access ([Dashboard](dashboard.md)) |
| `remove_after` | no | empty | Expiry date `YYYY-MM-DD`, set on both jobs and both serving endpoints as the tag `removeAfter`; [Expiry tag](#expiry-tag-removeafter) |

The workspace comes from your Databricks command-line interface (CLI) profile (`-p <profile>`); no
host or profile is committed. Catalog and schema names go into SQL unquoted, hence letters, digits
and underscores only.

## Variables in a file instead of command-line flags

Copy the template [`variable-overrides.example.json`](../variable-overrides.example.json) to
`.databricks/bundle/<target>/variable-overrides.json` (`<target>` is `no_app` or `full`) and replace
its placeholders; `databricks bundle` commands and `deploy.sh` both read it:

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
mkdir -p .databricks/bundle/no_app
cp variable-overrides.example.json .databricks/bundle/no_app/variable-overrides.json
# edit the copy: "<catalog>" and "<warehouse-id>" become your values
databricks bundle validate --strict -t no_app -p <profile>
```

- **What `.databricks/` is.** The Databricks CLI's hidden working folder next to `databricks.yml`,
  never committed (`.gitignore`); each copy of the repository (a local clone, a workspace Git
  folder) has its own. The variables file is the only file to edit there: the CLI manages the rest.
- **One settings file per target.** `.databricks/bundle/no_app/variable-overrides.json` applies only
  to `no_app`, and `.databricks/bundle/full/variable-overrides.json` only to `full`. For Path 2
  (`full`), make the file in `.databricks/bundle/full/`: with only the `no_app` one,
  `bundle validate -t full` stops with `no value assigned to required variable catalog`.
- **Precedence.** A `--var` flag wins over a `BUNDLE_VAR_<name>` environment variable, and both win
  over the file; the file wins over a target's `variables` in `databricks.yml` and over the defaults
  ([bundle variables](https://docs.databricks.com/aws/en/dev-tools/bundles/variables)).
- **The template holds only the two required settings.** Fill in its placeholders, `<catalog>` and
  `<warehouse-id>`. Add an optional key from the table above only when you change it, so the rest
  keep following the repo's defaults.
- **Run one copy of the demo at a time.** To change its names or start over, remove it first
  ([Teardown](teardown.md)), then set it up again. A second copy side by side is planned in
  [issue #10](https://github.com/databricks-industry-solutions/biosignals/issues/10).
- **Values only, never the workspace or a secret:** no host, profile, token or password belongs in
  the file.
- **`deploy.sh` reads the same file** (in `.databricks/bundle/full/`); its flags win over it. With
  the file in place, `./deploy.sh -p <profile>` needs no other flag.

## One schema per deployment

**Each person runs one copy of the demo at a time** (on one target, `no_app` or `full`). When
several people deploy in one workspace, **give every person's copy its own schema**
(`--var schema=<schema>`) **and its own `endpoint_prefix`.** What has to differ between two
people's copies:

| What | Same catalog | Different catalogs | Different workspaces sharing a metastore |
|---|---|---|---|
| `schema` (its tables and registered models) | must differ | can be the same | must differ, unless the catalog does |
| `endpoint_prefix` | must differ | must differ | can be the same |
| `app_name` (`full`) | must differ | must differ | can be the same |

**Simplest way, when several people deploy in one workspace:** each picks a short suffix for every
name, for example `--var schema=biosignals_<you> --var endpoint_prefix=bio_ecg12_<you>
--var app_name=ecg12-demo-<you>` (`app_name`: `full` target only). Each person's jobs, dashboard
and run history are already their own (their names start with `[dev <user>]`, and the run history
is in the person's home folder).

The names allow different characters, so use `_` in the schema and endpoint prefix, `-` in the app
name:

| Name | Allowed characters | Separator to use |
|---|---|---|
| `schema` | letters, digits, `_` | `_` |
| `endpoint_prefix` | letters, digits, `_`, `-` | `_`, to match the schema |
| `app_name` (`full`) | lowercase letters, digits, `-`; at most 30 characters | `-` |

- **Schema:** the table and model names are fixed (`common/config.py`). Both models are registered
  in the schema, as `<catalog>.<schema>.bio_ecg12_arr` and `<catalog>.<schema>.bio_ecg12_afib`, so
  two deployments in one schema would overwrite each other's data and models.
- **Endpoints and apps:** names are workspace-wide, whatever the catalog.
- **Jobs and dashboard:** the bundle's folder,
  `/Workspace/Users/<you>/.bundle/biosignals-ecg12-afib/<target>/`, not the catalog or schema,
  decides which jobs and dashboard a deploy updates. Changing the names in your settings does not
  make a second copy: the next deploy changes your copy's jobs and dashboard, and (`full`) replaces
  its app.
- **MLflow runs:** each copy has its own experiment, named after its target and schema
  ([Where the MLflow runs go](#where-the-mlflow-runs-go)).

Both targets use `mode: development` (job and dashboard names get a `[dev <user>]` prefix,
schedules deploy paused); there is no dev/prod split. To switch target, remove your copy completely
first ([Teardown](teardown.md)), then deploy the other target.

**If two deployments meet, the jobs stop** instead of overwriting each other: SETUP or DAILY with
"… belongs to another deployment of this demo … Set the bundle variable `schema` to a schema no
other deployment uses", or SETUP's `05_` with "Serving endpoint … already exists and serves … Set
the bundle variable endpoint_prefix to a unique value". DAILY also stops ("… no deployment owns it
yet") until SETUP has run. More: [Safeguards between deployments](architecture.md#safeguards-between-deployments).

## Where the MLflow runs go

Every MLflow run of the SETUP job (training in `02_` and `03_`, the gate in `04_`) goes to **one
experiment per copy**, the `mlflow_experiment` variable. Its default,
`/Users/${workspace.current_user.userName}/mlflow_experiments/biosignals/biosignals-ecg12-afib-${bundle.target}-${var.schema}`
(for example `.../biosignals-ecg12-afib-no_app-biosignals`), needs no edit in any workspace. SETUP
creates it if missing; `bundle destroy` leaves it, with its run history; a
[full teardown](teardown.md#full-teardown) deletes it. A `mlflow_experiment` you set yourself
stays as you set it.

**Copies deployed before this default** logged to the old shared
`/Users/<you>/mlflow_experiments/biosignals/biosignals-ecg12-afib`. Deploying one again starts a new,
empty run history; the old one stays. When none of your copies needs it any more, delete it by
hand (the first line prints its id):

```bash
databricks experiments get-by-name /Users/<you>/mlflow_experiments/biosignals/biosignals-ecg12-afib -p <profile> -o json | jq -r .experiment.experiment_id
databricks experiments delete-experiment <experiment-id> -p <profile>
```

To share one experiment with your team, point the variable elsewhere: `--var mlflow_experiment=/Shared/<folder>/<name>`, `deploy.sh --mlflow-experiment <path>`,
or `"mlflow_experiment"` in `variable-overrides.json`. The path must be inside a folder, which SETUP
creates if missing. The deployer needs permission to create that folder, or `CAN_EDIT` on an
experiment someone else created; without it SETUP stops before any training.
[How the experiment is set up](model-lifecycle.md#how-the-mlflow-experiment-is-set-up).

## Expiry tag (`removeAfter`)

**Optional.** Some workspaces run cleanup automation that deletes resources once the date in their `removeAfter`
tag (`YYYY-MM-DD`) has passed. To have it remove this demo's jobs and serving endpoints, pass the
date: `--var remove_after=<YYYY-MM-DD>` (or `BUNDLE_VAR_remove_after`, or `deploy.sh --remove-after
<YYYY-MM-DD>`). Without such automation, ignore the variable.

- **Jobs:** the bundle tags them. To change the date, redeploy with the new one
  (`databricks bundle deploy --var remove_after=<YYYY-MM-DD>` plus your usual `-t`, `-p` and `--var`
  values), without re-running SETUP. Pass the variable on every deploy: a deploy without it puts
  the empty value back.
- **Serving endpoints:** SETUP's `05_` tags them, so their tag changes only when SETUP runs again
  ([Expiry tag on the serving endpoints](architecture.md#expiry-tag-on-the-serving-endpoints)).
- **Not tagged:** the app, the dashboard, the MLflow experiment, the schema, tables and models
  ([Teardown](teardown.md)).
