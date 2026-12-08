# Deploy, configure, cost and teardown

[← ecg12-afib README](../README.md)

**Before you start:** the commands on this page need the latest Databricks command-line interface
(CLI) (tested with 1.24.0; [install](https://docs.databricks.com/aws/en/dev-tools/cli/install) or [update](https://docs.databricks.com/aws/en/dev-tools/cli/install#update)), `jq` and a logged-in profile;
Path 2 also needs apx and uv. The [quickstart](quickstart.md)
installs them and logs you in ([Step 1](quickstart.md#step-1-install-the-tools-once),
[Step 2](quickstart.md#step-2-log-in-to-your-workspace-once)). Commands are for macOS or Linux; on
Windows, do the [Windows setup](windows-setup.md) first.

## Deploy

The bundle (`databricks.yml` and `resources/`) lists the jobs, the dashboard and the app; a target
(`no_app` or `full`) picks which to deploy. Both paths deploy from the CLI:

| What | Target | How |
|---|---|---|
| Jobs + dashboard | `no_app` | [Path 1](#path-1-jobs-and-dashboard) |
| Everything, including the app | `full` | [Path 2](#path-2-everything-including-the-app) |

Both targets create the two jobs, the two serving endpoints and the dashboard; only `full` adds the
app, whose React user interface is built on your computer (`app/build_from_lockfiles.sh`).

These docs deploy from the CLI; to work in the workspace instead, see
[Deploy from one place](#deploy-from-one-place).

**What the deploying identity needs:** `USE CATALOG` and `CREATE SCHEMA` on the catalog (or, if the
schema exists, `USE SCHEMA`, `CREATE TABLE` and `CREATE MODEL` on it); serverless jobs, including
serverless GPU (graphics processing unit); permission to create Model Serving endpoints; `CAN_USE` on the warehouse; for
`full`, permission to create apps. Adding the embedding allowlist entry needs a workspace admin.

### Path 1: jobs and dashboard

The `export` line sets your values for every later `bundle` command in that terminal (add
`BUNDLE_VAR_schema=<schema>` for a schema other than `biosignals`). Or use a
[variables file](configuration.md#variables-in-a-file-instead-of-command-line-flags).

First check and preview:

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
export BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_warehouse_id=<id>
databricks bundle validate --strict -p <profile>
databricks bundle plan -p <profile>
```

These change none of your resources (they only add an empty bundle folder in your workspace).
`plan` shows what `deploy` will add, change or delete. On a first setup it lists only things to
create (`0 to change, 0 to delete`). If it lists anything to change, recreate or delete, stop: an
earlier copy is still there. Remove it first ([Teardown](teardown.md)).

Then deploy, run, and publish the dashboard again:

```bash
databricks bundle deploy -p <profile>
databricks bundle run ecg12_afib_setup -p <profile>
databricks bundle run ecg12_afib_daily -p <profile>
databricks bundle summary -p <profile> -o json | jq -r '.resources.dashboards.ecg12_afib_dashboard.id'
databricks lakeview publish <dashboard-id> --json '{"embed_credentials": true, "warehouse_id": "<id>"}' -p <profile>
```

- The last two commands publish the dashboard again after DAILY, with the profile you deployed
  with, so its Ask Genie works. Keep `embed_credentials` in the JSON (JavaScript Object Notation)
  body, `false` if you set it to `false` ([Dashboard](dashboard.md), Ask Genie).
- `lineage mismatch in state files` or `Unable to find dashboard [...]`: this folder was deployed to
  another workspace before; use a fresh clone, or delete `.databricks/bundle/<target>/` (move out a
  `variable-overrides.json` first).

### Path 2: everything, including the app

**Prerequisites:** [apx](https://github.com/databricks-solutions/apx) **0.3.8** exactly,
[uv](https://docs.astral.sh/uv/), the latest Databricks CLI (tested with 1.24.0), `jq`, `python3`,
and a CLI profile for your workspace (`databricks auth login -p <profile>`).

Moving an existing `no_app` setup to `full`? Run one copy at a time: tear it down first
([Teardown](teardown.md)), then deploy `full` fresh with `deploy.sh`; SETUP retrains the models.

**Settings file:** Path 2 reads only `.databricks/bundle/full/variable-overrides.json`, not the
`no_app` one. Make it from the template as for Path 1, with `full` in place of `no_app`
([Variables in a file](configuration.md#variables-in-a-file-instead-of-command-line-flags)), or
give the values as flags or `BUNDLE_VAR_` variables, as below.

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
./deploy.sh -p <profile> --catalog <catalog> --warehouse-id <id> [--run-daily]
```

It builds the app, shows its plan, deploys everything, runs SETUP, and stops at the first step
that fails ([What deploy.sh does](architecture.md#what-deploysh-does)). If the plan would change,
recreate or delete anything already deployed, it stops and asks `Continue? [y/N]`; without a
terminal to ask, it stops. On a first setup that means an earlier copy is still there: answer `n`
and remove it first ([Teardown](teardown.md)). To review the plan before running the script, run
these yourself first:

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
export BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_warehouse_id=<id>
app/build_from_lockfiles.sh
databricks bundle validate --strict -t full -p <profile>
databricks bundle plan -t full -p <profile>
```

- **`--run-daily`** also runs the DAILY job once, then publishes the dashboard again so its Ask
  Genie works (without it, the script prints the publish command).
- **Other options:** `--schema`, `--endpoint-prefix`, `--mlflow-experiment`, `--app-name`,
  `--viewer-group`, `--embed-credentials`, `--remove-after` (the [bundle variables](configuration.md)).
- **Embedding allowlist:** needs a workspace admin; `--skip-embed-allowlist` skips it and prints the
  domain for an admin to add (Settings > Security > Embed dashboards;
  [Manage dashboard and Genie Agent embedding](https://docs.databricks.com/aws/en/ai-bi/admin/embed)).
- **Re-running is safe:** every step updates in place. A redeploy changes what is deployed, so the
  script asks first: read the plan, then answer `y`, or add `--yes` once you have reviewed it.

**Without `deploy.sh`:** after the five commands above, the same steps by hand:

```bash
databricks bundle deploy -t full -p <profile>
databricks bundle run ecg12_afib_setup -t full -p <profile>
databricks apps get <app_name> -p <profile> -o json                        # note service_principal_client_id
databricks serving-endpoints get <endpoint_prefix>_arr -p <profile> -o json  # note id; same for _afib
databricks serving-endpoints update-permissions <endpoint-id> -p <profile> --json '{"access_control_list": [{"service_principal_name": "<app-sp-client-id>", "permission_level": "CAN_QUERY"}]}'
databricks bundle run ecg12_afib_app -t full -p <profile>
databricks bundle run ecg12_afib_daily -t full -p <profile>
```

Run `update-permissions` once per endpoint (`_arr` and `_afib`). Then a workspace admin adds the
app's address under Settings > Security > Embed dashboards, and you publish the dashboard (the last
two commands of [Path 1](#path-1-jobs-and-dashboard), with `-t full`).

### Deploy from one place

These docs deploy the demo from the CLI. Path 1 can also be deployed from a workspace Git folder with
the bundle editor ([Collaborate on bundles in the workspace](https://docs.databricks.com/aws/en/dev-tools/bundles/workspace),
[Deploy bundles and run workflows from the workspace](https://docs.databricks.com/aws/en/dev-tools/bundles/workspace-deploy));
Path 2 can't, because this repo's app is built on your computer first. Other apps can be built on
Databricks itself ([Get started with Databricks Apps](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/get-started)).
Deploy each deployment from one place: whichever deploys last sets what the jobs run
([Where to edit](adapt.md#where-to-edit)).

Changing the code? See [Adapt it to your own project](adapt.md).

## Configuration

`catalog` and `warehouse_id` are required; every other setting has a default. Give each deployment
its own `schema` and `endpoint_prefix`. Every setting: [Configuration](configuration.md).

## Cost

Billable resources ([Databricks pricing](https://www.databricks.com/product/pricing); actual use:
the [billable usage system table](https://docs.databricks.com/aws/en/admin/system-tables/billing)):

- **Serverless job runs:** SETUP trains and gates on serverless GPU (A10); DAILY runs on standard
  serverless. The DAILY schedule is paused.
- **Two Model Serving endpoints:** workload size Small with scale-to-zero, so they cost only while
  they serve. An open Live tab in the app keeps both awake; they scale to zero once no page is
  open. Waking takes minutes ([Scale-to-zero and the app](architecture.md#scale-to-zero-and-the-app)):
  before a demo, open the Live tab a few minutes early.
- **The SQL (Structured Query Language) warehouse**, while the dashboard runs queries.
- **The app**, while it is running (`databricks apps stop <app_name> -p <profile>` stops it).
- **Storage**, which grows: the tables in your schema, the model versions each SETUP run
  registers, and the MLflow experiment's runs ([Teardown](teardown.md)).

## Teardown

How to remove the demo, or start fresh: [Teardown](teardown.md).
