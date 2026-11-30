# Deploy, configure, cost and teardown

[← ecg12-afib README](../README.md)

**Before you start:** deploying from the workspace's bundle editor (Path 1a) needs no local tools. The
CLI commands on this page need the Databricks CLI 0.286.0 or later and a logged-in profile; Path 2 also
needs apx and uv. New to these? The [quickstart](quickstart.md) installs them and logs you in step by
step ([Step 1](quickstart.md#step-1-install-the-tools-once), [Step 2](quickstart.md#step-2-log-in-to-your-workspace-once)).

## Deploy

Pick what to deploy (the bundle's target) and where to deploy it from:

| What | From the workspace (bundle editor, no local tools) | From the CLI (your computer) |
|---|---|---|
| Jobs + dashboard (target `no_app`) | [Path 1a](#path-1a-jobs-and-dashboard-from-the-workspace) | [Path 1b](#path-1b-jobs-and-dashboard-from-the-cli) |
| Everything, including the app (target `full`) | not possible: the app is built on your computer first | [Path 2](#path-2-everything-including-the-app-from-the-cli) |

Both targets create the two jobs, the two serving endpoints and the dashboard; only `full` adds the
app. Keep using the same way for a given deployment ([Pick one way to deploy](#pick-one-way-to-deploy)).

The bundle editor can't deploy `full`: the app's build folder (`app/.build`) is made by
`app/build_from_lockfiles.sh` on your computer and isn't in the repository, so the editor stops with
`stat app/.build: no such file or directory`.

**What the deploying identity needs:** `USE CATALOG` and `CREATE SCHEMA` on the catalog (or, if the
schema exists, `USE SCHEMA`, `CREATE TABLE` and `CREATE MODEL` on it); serverless jobs, including
serverless GPU; permission to create Model Serving endpoints; `CAN_USE` on the warehouse; for
`full`, permission to create apps. Adding the embedding allowlist entry needs a workspace admin.

### Path 1a: jobs and dashboard, from the workspace

**For you if you have no local tools: everything happens in the workspace's bundle editor.**

1. Clone this repository into the workspace as a Git folder.
2. Set the required variables without editing the committed `databricks.yml`. In the Git folder,
   create `projects/ecg12-afib/.databricks/bundle/no_app/variable-overrides.json` from the template
   `projects/ecg12-afib/variable-overrides.example.json`, with your values in place of the placeholders:
   ```json
   {"catalog": "<catalog>", "warehouse_id": "<warehouse-id>"}
   ```
   Add `"schema": "<your_schema>"` for a schema of this deployment's own, and any other variable from
   [Configuration](configuration.md) ([Variables in a file instead of command-line flags](configuration.md#variables-in-a-file-instead-of-command-line-flags)).
   If the bundle editor still reports a required variable without a value, set the values under
   `targets.no_app.variables` in your Git folder's copy of `databricks.yml` instead, and do not
   commit that change.
3. Open `projects/ecg12-afib/databricks.yml` in the bundle editor and deploy (target `no_app`, the
   default). Then run `ecg12_afib_setup`, then `ecg12_afib_daily`, from the Deployments tab.
4. Open the dashboard and publish it once more (**Publish**, upper right), so its Ask Genie works.
   Publish as the person who deployed: viewers' queries run with the publisher's credentials
   ([Dashboard](dashboard.md), Ask Genie).

### Path 1b: jobs and dashboard, from the CLI

**For you if you have the Databricks CLI on your computer and a clone of this repository.**

Needs the Databricks CLI 0.286.0 or later and a logged-in profile (quickstart
[Step 1](quickstart.md#step-1-install-the-tools-once) and [Step 2](quickstart.md#step-2-log-in-to-your-workspace-once)).
The `export` line sets your values once, for every `bundle` command after it in the same terminal
(add `BUNDLE_VAR_schema=<schema>` for a schema other than `biosignals`; in a new terminal, run it
again). A `--var` flag wins over these values, and they win over a
[variables file](configuration.md#variables-in-a-file-instead-of-command-line-flags), which you can
use instead. In PowerShell, set each one as `$env:BUNDLE_VAR_catalog = "<catalog>"`.

```bash
cd projects/ecg12-afib
export BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_warehouse_id=<id>
databricks bundle validate --strict -p <profile>
databricks bundle plan -p <profile>
databricks bundle deploy -p <profile>
databricks bundle run ecg12_afib_setup -p <profile>
databricks bundle run ecg12_afib_daily -p <profile>
databricks bundle summary -p <profile> -o json | jq -r '.resources.dashboards.ecg12_afib_dashboard.id'
databricks lakeview publish <dashboard-id> --json '{"embed_credentials": true, "warehouse_id": "<id>"}' -p <profile>
```

- `plan` shows what `deploy` will add, change or delete, without changing anything.
- The last two commands publish the dashboard again after DAILY, so its Ask Genie works. The first
  prints `<dashboard-id>` (without `jq`: the part of the dashboard's URL after `/dashboardsv3/` in
  the plain summary). Publish with the profile you deployed with: viewers' queries run with the
  publisher's credentials ([Dashboard](dashboard.md), Ask Genie). Keep `embed_credentials` in the
  JSON, and write `false` if you set it to `false` (the API's default for a missing one is `true`).
- Deployed this folder to another workspace before? Its old state in `.databricks/bundle/<target>/`
  makes `plan` stop with `lineage mismatch in state files` (or `deploy` with `Unable to find dashboard [...]`):
  use a fresh clone for each workspace, or delete that folder (move out a `variable-overrides.json` first).

### Path 2: everything including the app, from the CLI

**For you if you want the app too: `deploy.sh` builds it on your computer and deploys everything.**

Moving an existing setup to `full`? The cleanest way is to tear it down first ([Teardown](teardown.md),
including any app you created with separate CLI steps), then deploy `full` fresh with `deploy.sh`.
Teardown deletes the trained models and tables, so the SETUP run retrains them. (Adding the app on
its own to an existing `no_app` setup avoids retraining, but leaves the app outside the bundle, to
manage by hand.)

**Prerequisites:** [apx](https://github.com/databricks-solutions/apx) **0.3.8** exactly (it brings
its own bun, which builds the UI), [uv](https://docs.astral.sh/uv/), the Databricks CLI 0.286.0 or
later, `jq`, `python3`, and a CLI profile for your workspace (`databricks auth login -p <profile>`).
The app's wheel and compiled UI are not committed: `deploy.sh` builds them from the lockfiles.

```bash
cd projects/ecg12-afib
./deploy.sh -p <profile> --catalog <catalog> --warehouse-id <id> [--run-daily]
```

`deploy.sh` checks its flags and the prerequisites, builds the app, validates and plans the bundle,
deploys it, runs the SETUP job, lets the app query the endpoints, starts the app and adds it to the
dashboard-embedding allowlist. It stops with an error at the first step that fails. Each step:
[What deploy.sh does](architecture.md#what-deploysh-does).

- **`--run-daily`** also runs the DAILY job once and then publishes the dashboard again, so its Ask
  Genie works. Without it, the script prints the publish command to run once DAILY has run.
- **Other options:** `--schema`, `--endpoint-prefix`, `--mlflow-experiment`, `--app-name`,
  `--viewer-group`, `--embed-credentials`, `--remove-after` (the [bundle variables](configuration.md)).
- **Embedding allowlist:** adding the app's domain needs a workspace admin; `--skip-embed-allowlist`
  skips it and prints the domain. If the dashboard does not show in the app, an admin adds it by hand
  (Settings > Security > Embed dashboards).
- **Re-running is safe:** every step updates in place, and the SETUP job retrains and re-gates both models.

### Pick one way to deploy

- **From the workspace** (the bundle editor, [Path 1a](#path-1a-jobs-and-dashboard-from-the-workspace)): the jobs run the notebooks in your Git folder
  ([source-linked deployment](https://docs.databricks.com/aws/en/dev-tools/bundles/workspace-deploy)).
- **From the CLI** ([Path 1b](#path-1b-jobs-and-dashboard-from-the-cli), or `deploy.sh` in [Path 2](#path-2-everything-including-the-app-from-the-cli)): the
  CLI uploads a copy of the project, with your local edits, and the jobs run that copy
  ([`workspace.sync_mode`](https://docs.databricks.com/aws/en/dev-tools/bundles/reference#workspacesync_mode)).

> **Why:** both ways update the same jobs, so mixing them doesn't itself cause an error, but the
> jobs then run whichever copy the last deploy used. **An edit can then have no effect.** To
> switch, redeploy from the new way (no teardown needed).

## Configuration

`catalog` and `warehouse_id` are required; every other setting has a default. Give each deployment
its own `schema` and `endpoint_prefix`. Every setting, and how to set them once in a file:
[Configuration](configuration.md) ([Variables in a file](configuration.md#variables-in-a-file-instead-of-command-line-flags),
[Expiry tag](configuration.md#expiry-tag-removeafter), [One schema per deployment](configuration.md#one-schema-per-deployment),
[Where the MLflow runs go](configuration.md#where-the-mlflow-runs-go)).

## Cost

These are billable resources in your workspace:

- **Serverless job runs:** SETUP trains and gates on serverless GPU (A10); DAILY runs on standard
  serverless. The DAILY schedule is paused.
- **Two Model Serving endpoints:** workload size Small with scale-to-zero, so they cost only while
  they serve, and the first request after idling waits for them to start. While someone has the
  app's Live tab open, its warm-up pings keep both endpoints awake (one request each every 10
  minutes); they scale to zero again once no page is open.
- **The SQL warehouse**, while the dashboard runs queries.
- **The app**, while it is running (`databricks apps stop <app_name> -p <profile>` stops it).

## Teardown

[Teardown](teardown.md) removes a deployment. `bundle destroy` removes the jobs, the dashboard and
(`full`) the app; then, only after a check that the schema belongs to this deployment, you delete
its serving endpoints, models and tables (and, optionally, the MLflow experiment). The trained
models are gone afterwards: a new deployment's SETUP run trains them again.
