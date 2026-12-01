# Configuration

[← ecg12-afib README](../README.md)

Settings are bundle variables (`databricks.yml`). Pass them as `--var name=value` on every bundle
command (or export `BUNDLE_VAR_<name>`), or set them once in a file (below). `bundle validate`
refuses to run without the required ones. How to deploy: [deploy.md](deploy.md).

| Variable | Required | Default | Used for |
|---|---|---|---|
| `catalog` | **yes** | — | Unity Catalog catalog of every table, model and inference table (jobs: `catalog_name`; dashboard: `dataset_catalog`; app: `ECG_DEMO_REACT_CATALOG`). Letters, digits and underscores only |
| `warehouse_id` | **yes** | — | SQL warehouse the dashboard runs on |
| `schema` | no | `biosignals` | Unity Catalog schema (jobs: `schema_name`; dashboard: `dataset_schema`; app: `ECG_DEMO_REACT_UC_SCHEMA`); `01_` creates it if needed. Letters, digits and underscores only. **One schema per deployment** (below) |
| `endpoint_prefix` | no | `bio_ecg12` | Prefix of the two serving endpoints, `<endpoint_prefix>_arr` and `<endpoint_prefix>_afib` (letters, digits, `_`, `-`; SETUP job: `endpoint_prefix`; app: `ECG_DEMO_REACT_ENDPOINT_PREFIX`). Endpoint names are workspace-wide: use a value no other deployment in your workspace uses |
| `mlflow_experiment` | no | `/Users/<deployer>/mlflow_experiments/biosignals/biosignals-ecg12-afib` | MLflow experiment (absolute workspace path) of every SETUP-job run: training (`02_`, `03_`) and the validation gate (`04_`) (SETUP job: `mlflow_experiment`). Outlives `bundle destroy`; [Where the MLflow runs go](#where-the-mlflow-runs-go) |
| `app_name` | no | `ecg12-demo` | Name of the Databricks App (`full` target). Lowercase letters, digits and hyphens, at most 30 characters. Override it if that name is already taken in your workspace (app names are workspace-wide) |
| `viewer_group` | no | `users` | Group granted `CAN_READ` on the dashboard and `CAN_USE` on the app |
| `embed_credentials` | no | `true` | `true`: the published dashboard runs every viewer's queries with the deploying identity's credentials (fine for this synthetic data only). **Set `false` if you adapt the project to real data**, and grant the viewers access ([Dashboard](dashboard.md)) |
| `remove_after` | no | empty | Expiry date `YYYY-MM-DD`, set on both jobs and both serving endpoints as the tag `removeAfter`; [Expiry tag](#expiry-tag-removeafter) |

The workspace itself comes from your Databricks CLI profile (`-p <profile>`); no host or profile
is committed. Catalog and schema names go into SQL and model names unquoted, so the jobs and
`deploy.sh` accept only letters, digits and underscores (Unity Catalog allows more, such as
hyphens, but only inside backticks).

## Variables in a file instead of command-line flags

`databricks bundle` commands, `deploy.sh` and the workspace's bundle editor can all read the values
from a file. Copy the template [`variable-overrides.example.json`](../variable-overrides.example.json)
to `.databricks/bundle/<target>/variable-overrides.json` (`<target>` is `no_app` or `full`) and
replace its placeholders:

```bash
cd projects/ecg12-afib
mkdir -p .databricks/bundle/no_app
cp variable-overrides.example.json .databricks/bundle/no_app/variable-overrides.json
# edit the copy: "<catalog>" and "<warehouse-id>" become your values
databricks bundle validate --strict -t no_app -p <profile>
```

- **One file per target.** The bundle reads the file only for the target whose folder it is in.
- **Precedence.** A `--var` flag wins over a `BUNDLE_VAR_<name>` environment variable, and both win
  over the file; the file wins over a target's `variables` in `databricks.yml` and over the defaults
  ([bundle variables](https://docs.databricks.com/aws/en/dev-tools/bundles/variables), Precedence
  order). The docs advise using the same approach for `bundle deploy` and `bundle run`.
- **Add only what you change.** The template holds the two variables without a default, `catalog`
  and `warehouse_id`. To change another one, add it as a key with your value, for example
  `"schema": "<your_schema>", "endpoint_prefix": "<your_prefix>"` for a deployment of your own next
  to another one (and `"app_name"` for the `full` target). The defaults stay in `databricks.yml` only.
- **Values only, never the workspace or a secret.** The workspace comes from `-p <profile>`; no
  host, profile, token or password belongs in the file. `.databricks/` is in the repository's
  `.gitignore`, so the copy never ends up in a commit.
- **`deploy.sh` reads the same file** (in `.databricks/bundle/full/`), and its flags (`--catalog`,
  `--schema`, `--endpoint-prefix`, `--app-name`, ...) win over it, as `--var` does. With the file
  in place, `./deploy.sh -p <profile>` needs no other flag.

## Expiry tag (`removeAfter`)

Some workspaces run cleanup automation that deletes resources once the date in their `removeAfter`
tag (`YYYY-MM-DD`) has passed. To have it remove this demo's jobs and serving endpoints, pass the
date: `--var remove_after=<YYYY-MM-DD>` (or `BUNDLE_VAR_remove_after`, or `deploy.sh --remove-after
<YYYY-MM-DD>`). The default is empty, which names no date and schedules nothing for removal. A
workspace without such automation can ignore the variable.

- **Jobs:** the bundle tags them (`presets.tags`, next to the `dev` tag of development mode). To
  change the date, redeploy with the new one (`databricks bundle deploy --var remove_after=<YYYY-MM-DD>`
  plus your usual `-t`, `-p` and `--var` values): the jobs' tags change in place, without re-running
  SETUP (`deploy.sh` would re-run it). Pass the variable on each deploy: a deploy without it puts
  the empty value back.
- **Serving endpoints:** the SETUP job's `05_` tags them, so their tag changes only when SETUP runs
  again. It stops on a date not in `YYYY-MM-DD` form before changing any endpoint, and only warns
  if tagging fails. Details: [Expiry tag on the serving endpoints](architecture.md#expiry-tag-on-the-serving-endpoints).
- **Not tagged:** the app and the dashboard (bundle apps and dashboards take no tags), the MLflow
  experiment, the schema, tables and models. Remove those as [Teardown](teardown.md) describes.

## One schema per deployment

**Give every deployment its own schema** (`--var schema=<schema>`) **and its own `endpoint_prefix`.**
The model names (`bio_ecg12_arr`, `bio_ecg12_afib`), their inference tables
(`bio_ecg12_arr_payload`, `bio_ecg12_afib_payload`) and every other table name are fixed in
`common/config.py`. Two deployments in one `<catalog>.<schema>` would share them: one SETUP run
would overwrite the other's training data and move its `@champion`, the other's DAILY job would
then score with those models, and either teardown would delete models the other still serves.
Serving endpoint names are workspace-wide, so they come from `endpoint_prefix`.

**Why there can be several deployments.** Each target (`no_app`, `full`), each person, and each
workspace sharing a Unity Catalog metastore with another is its own deployment, with its own folder
and state under `/Workspace/Users/<you>/.bundle/biosignals-ecg12-afib/<target>/`. There is no
dev/prod split: both targets use `mode: development` (job and dashboard names get a `[dev <user>]`
prefix, the `no_app` dashboard's name also ends in `[no_app]`, the app name is not prefixed, and
schedules deploy paused). Pick one target per workspace; to switch in the same schema, remove the
first completely ([Teardown](teardown.md), including `ecg12_afib_deployment`), or give the second its
own `schema`.

**If two deployments meet, the jobs stop** instead of overwriting each other:

- Schema: the first task of SETUP and of DAILY stops before writing anything, with "… belongs to
  another deployment of this demo … Set the bundle variable `schema` to a schema no other deployment
  uses". DAILY also stops when no deployment owns the schema yet: run SETUP first.
- Endpoint: SETUP's `05_` stops, having changed neither endpoint, with "Serving endpoint … already
  exists and serves … Set the bundle variable endpoint_prefix to a unique value".

A deployment made before this check existed stops at its next DAILY run with "… has no
ecg12_afib_deployment table, so no deployment owns it yet": run its SETUP job once. How the checks
work: [Safeguards between deployments](architecture.md#safeguards-between-deployments).

## Where the MLflow runs go

Every MLflow run of the SETUP job (training in `02_` and `03_`, the gate in `04_`) goes to **one
experiment**, the `mlflow_experiment` variable. Its default,
`/Users/${workspace.current_user.userName}/mlflow_experiments/biosignals/biosignals-ecg12-afib`, is a
project folder in the home folder of whoever deploys, so it needs no edit in any workspace. The
SETUP job creates it if it is missing, and `bundle destroy` leaves it, with its run history. By
default your `no_app` and `full` targets, and deployments to different schemas, share it.

To keep a deployment's runs separate, or to share one experiment with your team, point the
variable elsewhere: `--var mlflow_experiment=/Shared/<folder>/<name>`, `deploy.sh
--mlflow-experiment <path>`, or `"mlflow_experiment"` in `variable-overrides.json`. The path must
be inside a folder, which the SETUP job creates if it is missing. The job's identity (the deployer,
in development mode) needs permission to create that folder, or `CAN_EDIT` on an experiment someone
else created; without it SETUP stops at that step, before any training.

How the experiment is set up, how to tell shared runs apart, and why the default is the home folder:
[Model lifecycle](model-lifecycle.md#how-the-mlflow-experiment-is-set-up).
