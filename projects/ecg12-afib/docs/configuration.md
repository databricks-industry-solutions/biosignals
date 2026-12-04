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
| `mlflow_experiment` | no | `/Users/<deployer>/mlflow_experiments/biosignals/biosignals-ecg12-afib` | MLflow experiment (absolute workspace path) of every SETUP-job run: training (`02_`, `03_`) and the validation gate (`04_`) (SETUP job: `mlflow_experiment`). Outlives `bundle destroy`; [Where the MLflow runs go](#where-the-mlflow-runs-go) |
| `app_name` | no | `ecg12-demo` | Name of the Databricks App (`full` target). Lowercase letters, digits and hyphens, at most 30 characters. Override it if that name is already taken in your workspace (app names are workspace-wide) |
| `viewer_group` | no | `users` | Group granted `CAN_READ` on the dashboard and `CAN_USE` on the app |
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
cd projects/ecg12-afib
mkdir -p .databricks/bundle/no_app
cp variable-overrides.example.json .databricks/bundle/no_app/variable-overrides.json
# edit the copy: "<catalog>" and "<warehouse-id>" become your values
databricks bundle validate --strict -t no_app -p <profile>
```

- **What `.databricks/` is.** The Databricks CLI's hidden working folder next to `databricks.yml`,
  never committed (`.gitignore`); each copy of the repository (a local clone, a workspace Git
  folder) has its own. The variables file is the only file to edit there: the CLI manages the rest.
- **One settings file per target.** `.databricks/bundle/no_app/variable-overrides.json` applies only
  to `no_app`, and `.databricks/bundle/full/variable-overrides.json` only to `full`.
- **Precedence.** A `--var` flag wins over a `BUNDLE_VAR_<name>` environment variable, and both win
  over the file; the file wins over a target's `variables` in `databricks.yml` and over the defaults
  ([bundle variables](https://docs.databricks.com/aws/en/dev-tools/bundles/variables)).
- **The template lists every setting.** Fill in the two placeholders, `<catalog>` and
  `<warehouse-id>`; every other line is its `databricks.yml` default (the CLI fills in
  `${workspace.current_user.userName}` in `mlflow_experiment`). Change what you need. Delete any
  line you don't change, so it keeps following the repo's default. A deployment next to another one
  changes at least `schema` and `endpoint_prefix` (and `app_name` for `full`)
  ([One schema per deployment](#one-schema-per-deployment)).
- **Values only, never the workspace or a secret:** no host, profile, token or password belongs in
  the file.
- **`deploy.sh` reads the same file** (in `.databricks/bundle/full/`); its flags win over it. With
  the file in place, `./deploy.sh -p <profile>` needs no other flag.

## One schema per deployment

**Give every deployment its own schema** (`--var schema=<schema>`) **and its own `endpoint_prefix`.**
Each target (`no_app`, `full`), person and workspace is its own deployment. What has to differ
between two deployments:

| What | Same catalog | Different catalogs | Different workspaces sharing a metastore |
|---|---|---|---|
| `schema` (its tables and registered models) | must differ | can be the same | must differ, unless the catalog does |
| `endpoint_prefix` | must differ | must differ | can be the same |
| `app_name` (`full`) | must differ | must differ | can be the same |
| User or target | must differ | must differ | separate already |

**Simplest way, when several people deploy in one workspace:** each picks a short suffix for every
name, for example `--var schema=biosignals_<you> --var endpoint_prefix=bio_ecg12_<you>
--var app_name=ecg12-demo-<you>` (`app_name`: `full` target only). Each person's jobs and dashboard
are already their own (their names start with `[dev <user>]`). Use the same pattern to move a
deployment to a new catalog or schema ([Redeploying after a change](adapt.md#redeploying-after-a-change)).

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
- **User or target:** the bundle's folder,
  `/Workspace/Users/<you>/.bundle/biosignals-ecg12-afib/<target>/`, not the catalog or schema,
  decides which jobs and dashboard a deploy updates.
- **MLflow runs:** a user's deployments share one experiment unless you set `mlflow_experiment`
  ([Where the MLflow runs go](#where-the-mlflow-runs-go)).

Both targets use `mode: development` (job and dashboard names get a `[dev <user>]` prefix,
schedules deploy paused); there is no dev/prod split. To switch target in the same schema, remove
the first deployment completely ([Teardown](teardown.md)), or give the second its own `schema`.

**If two deployments meet, the jobs stop** instead of overwriting each other: SETUP or DAILY with
"… belongs to another deployment of this demo … Set the bundle variable `schema` to a schema no
other deployment uses", or SETUP's `05_` with "Serving endpoint … already exists and serves … Set
the bundle variable endpoint_prefix to a unique value". DAILY also stops ("… no deployment owns it
yet") until SETUP has run. More: [Safeguards between deployments](architecture.md#safeguards-between-deployments).

## Where the MLflow runs go

Every MLflow run of the SETUP job (training in `02_` and `03_`, the gate in `04_`) goes to **one
experiment**, the `mlflow_experiment` variable. Its default,
`/Users/${workspace.current_user.userName}/mlflow_experiments/biosignals/biosignals-ecg12-afib`,
needs no edit in any workspace. SETUP creates it if missing; `bundle destroy` leaves it, with its
run history. By default all your deployments share it.

To keep a deployment's runs separate, or share one experiment with your team, point the variable
elsewhere: `--var mlflow_experiment=/Shared/<folder>/<name>`, `deploy.sh --mlflow-experiment <path>`,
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
