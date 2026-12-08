# Deploy the ECG/AFib project via the CLI: step-by-step (macOS and Linux, no CLI experience needed)

[← ecg12-afib README](../README.md)

Replace anything in `<angle brackets>` with your own values. The demo deploys and runs as it is; to
change it, see [Adapt it to your own project](adapt.md). Tested on AWS (Amazon Web
Services) and Azure, not yet on Google Cloud. Links go to the AWS docs: for
Azure, pick **Azure** in the cloud menu at the top right of a page (it opens the same page on
Microsoft Learn); for Google Cloud, change `/aws/` to `/gcp/` in the address. Commands are for the macOS Terminal or a Linux terminal. On Windows, do the one-time
[Windows setup](windows-setup.md) first.

## Before you start

The **SETUP** job makes synthetic data and trains, checks and serves 2 models; the **DAILY** job
scores one simulated day. Pick a path (the names match [Deploy](deploy.md)):

| | **Path 1: jobs and dashboard** | **Path 2: everything, including the app** |
|---|---|---|
| You get | 2 [jobs](https://docs.databricks.com/aws/en/jobs/), 2 [serving endpoints](https://docs.databricks.com/aws/en/machine-learning/model-serving/), the [dashboard](https://docs.databricks.com/aws/en/dashboards/) | all of Path 1, plus the [Databricks App](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/) |
| Tools (step 1) | Databricks CLI (command-line interface), Git, jq | also Python 3, uv, apx |

- **Terms:** the *[Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/tutorial)* acts in your workspace as you; a
  *[profile](https://docs.databricks.com/aws/en/dev-tools/cli/profiles)* is its saved login; a *SQL (Structured Query Language) warehouse* runs the dashboard.
- **You need:** [`USE CATALOG` and `CREATE SCHEMA`](https://docs.databricks.com/aws/en/data-governance/unity-catalog/access-control/privileges-reference) on a catalog; serverless jobs with [serverless GPU](https://docs.databricks.com/aws/en/compute/serverless/gpu)
  (graphics processing unit); permission to create serving endpoints (and, for Path 2, apps); `CAN_USE`
  on a SQL warehouse; rights to install software on your computer.
- **Time and cost:** 15–20 minutes, then 30–60 while SETUP runs; billable until step 8.
- **Who sees the dashboard:** by default every workspace user, with your credentials (`deploy.sh`
  warns about it): fine for this synthetic demo; before using real data, see [Dashboard](dashboard.md).
- **One copy at a time:** run one copy of the demo, on one path. To move from Path 1 to Path 2, or to
  change its names, remove it first (step 8), then set it up again.

## Step 1. Install the tools (once)

| Tool | Path | Install page |
|---|---|---|
| The latest Databricks CLI (tested with 1.24.0) | 1, 2 | [Install](https://docs.databricks.com/aws/en/dev-tools/cli/install) or [update](https://docs.databricks.com/aws/en/dev-tools/cli/install#update) the Databricks CLI |
| Git | 1, 2 | [git-scm.com/downloads](https://git-scm.com/downloads) |
| jq | 1, 2 | [jqlang.org/download](https://jqlang.org/download/) |
| Python 3 | 2 | [python.org/downloads](https://www.python.org/downloads/) (often already installed on Linux) |
| uv | 2 | [uv installation](https://docs.astral.sh/uv/getting-started/installation/) |
| [apx](https://github.com/databricks-solutions/apx) **0.3.8 exactly** | 2 | the line below |

Install apx with:

```bash
curl -fsSL https://databricks-solutions.github.io/apx/install.sh | sh -s -- --version v0.3.8
```

Or download `apx-aarch64-darwin` (Apple-silicon Mac), `apx-x86_64-darwin` (Intel Mac) or
`apx-x86_64-linux` from the [release page](https://github.com/databricks-solutions/apx/releases/tag/v0.3.8),
rename it `apx`, run `chmod +x apx` and move it to `~/.local/bin`.

Reopen the terminal, then check:

```bash
databricks --version     # the latest (tested with 1.24.0)
git --version
jq --version
# Path 2 also:
python3 --version
uv --version
apx --version            # must print apx 0.3.8
```

## Step 2. Log in to your workspace (once)

```bash
databricks auth login --host https://<your-workspace-url> --profile <profile>
```

`<your-workspace-url>` is your browser's address in Databricks up to the first `/`; `<profile>` is
any short name, e.g. `myws` ([CLI authentication](https://docs.databricks.com/aws/en/dev-tools/cli/authentication)). Log in in the browser that opens (if none opens, copy the printed link
into a browser). Check it worked (prints your user name):

```bash
databricks current-user me -p <profile>
```

## Step 3. Download the code

```bash
cd ~
git clone https://github.com/databricks-industry-solutions/biosignals.git
cd biosignals/projects/ecg12-afib
```

Run every later command from this `projects/ecg12-afib` folder.

## Step 4. Find your catalog and warehouse

```bash
databricks catalogs list -p <profile>        # pick a catalog you can write to
databricks warehouses list -p <profile>      # copy the ID of a SQL warehouse
```

The demo creates the schema `biosignals` in that catalog (already deployed there? See step 9).

## Step 5. Deploy

These are [`bundle` commands](https://docs.databricks.com/aws/en/dev-tools/cli/bundle-commands) for this project's
[bundle](https://docs.databricks.com/aws/en/dev-tools/bundles); `--var` sets a [bundle variable](https://docs.databricks.com/aws/en/dev-tools/bundles/variables).
Keep each command on **one line**, and keep deploying from this terminal
([why](deploy.md#deploy-from-one-place)).

### Path 1: jobs and dashboard

First check and preview:

```bash
databricks bundle validate --strict -t no_app -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id>
databricks bundle plan -t no_app -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id>
```

These change none of your resources (they only add an empty bundle folder in your workspace). On a
first setup, `plan` lists only things to create (`0 to change, 0 to delete`). If it lists anything
to change, recreate or delete, stop: an earlier copy is still there. Remove it first
([Teardown](teardown.md)).

Then deploy and run (SETUP takes 30–60 minutes, then one DAILY day):

```bash
databricks bundle deploy -t no_app -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id>
databricks bundle run ecg12_afib_setup -t no_app -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id>
databricks bundle run ecg12_afib_daily -t no_app -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id>
```

Then publish the dashboard again, with the same profile, so **Ask Genie** works
([why](dashboard.md)). The first line prints `<dashboard-id>`:

```bash
databricks bundle summary -t no_app -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id> -o json | jq -r '.resources.dashboards.ecg12_afib_dashboard.id'
databricks lakeview publish <dashboard-id> --json '{"embed_credentials": true, "warehouse_id": "<warehouse-id>"}' -p <profile>
```

Write `"embed_credentials": false` if you deployed with it set to `false`, and keep the field either
way: a missing one means `true`. Or click **Publish** on the dashboard.

To drop the `--var` options, make a settings folder (a fresh clone doesn't have it yet; if it
exists, the first line does nothing), copy the template into it, and fill in its `<catalog>` and
`<warehouse-id>` ([more](configuration.md#variables-in-a-file-instead-of-command-line-flags)). Already have a
settings file there? Skip the copy line: it would replace yours.

```bash
mkdir -p .databricks/bundle/no_app
cp variable-overrides.example.json .databricks/bundle/no_app/variable-overrides.json
```

Path 2 reads its own settings file, in `.databricks/bundle/full/`: to use a file there, make it the
same way with `full` in place of `no_app` in both lines.

### Path 2: everything, including the app

```bash
./deploy.sh -p <profile> --catalog <catalog> --warehouse-id <warehouse-id> --run-daily
```

It runs the same bundle commands as Path 1 (SETUP takes 30–60 minutes), plus the steps for the
[app](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/deploy): build it, give it access to
the endpoints, start it and allow the dashboard inside it ([every step](architecture.md#what-deploysh-does)).
It ends with `Done. App: https://...`. Not a
workspace admin? Add `--skip-embed-allowlist`; it prints the setting an admin must add.
`./deploy.sh --help` lists every option.

It shows its plan before it deploys. It asks `Continue? [y/N]` only if the plan would delete or
replace something already deployed, or move the jobs to another schema or endpoint prefix. It
also asks if it cannot read the deployed settings. On a
first setup, answer `n`: an earlier copy is still there, so remove it first ([Teardown](teardown.md)).
When you mean it, read the plan, then answer `y` (in a script, add `--yes`).

## Step 6. Check it worked

In the workspace:

- **Jobs & Pipelines**: SETUP and DAILY show "Succeeded". Their names start with `[dev <your name>]` ([development mode](https://docs.databricks.com/aws/en/dev-tools/bundles/deployment-modes)).
- **Serving**: `bio_ecg12_arr` and `bio_ecg12_afib` show **Ready**.
- **Dashboards**: "ECG-AFib 12-lead Demo (batch + live)". Its live tiles show an error until 20 to
  60 minutes after the app's first requests; then refresh.
- **Apps** (Path 2): pick a rhythm, click **Triage → Classify**. "App Not Available" at first? Wait a few
  minutes and reload.

### More than one day on the dashboard

Each DAILY run adds one day. To add past days, run it with a date and its job ID (the number in
the DAILY job's page address):

```bash
databricks jobs run-now --json '{"job_id": <daily-job-id>, "job_parameters": {"run_date": "2026-11-17"}}' -p <profile>
```

Run one date at a time. Or resume the job's paused schedule (**Schedules & Triggers**); it then
bills daily, and a later deploy pauses it again.

## Step 7. Look around

SETUP runs `workflow/01` to `05`, DAILY `06` to `08`; click a task in a job run to see its output.
How it all works: [architecture](architecture.md).

## Step 8. Remove the demo (when you are done)

Follow [Teardown](teardown.md), in the same terminal. To only stop
costs, stop the app in **Apps**; idle endpoints scale to zero.

## Step 9. If something goes wrong

Re-running any step is safe. Stuck on an error? [Genie Code](https://docs.databricks.com/aws/en/genie-code/)
can explain it. A fix it makes in the workspace doesn't reach your clone, and setting values it
fills in may be guesses ([Where to edit](adapt.md#where-to-edit)).

| Message | What to do |
|---|---|
| `command not found` / "is not recognized" | Reopen the terminal, or reinstall the tool (step 1) |
| `refresh token is invalid` / not logged in | Log in again (step 2) |
| `need apx 0.3.8 exactly` | Re-run the apx line (step 1) |
| App name already taken | Add `--app-name <your-name>` (lowercase, digits, hyphens; at most 30 characters) |
| **Already deployed**: the schema belongs to another deployment | Your own earlier copy? Remove it first ([Teardown](teardown.md)). Someone else's? Add your own schema **and** endpoint prefix: `--schema <your_schema> --endpoint-prefix <your_prefix>` (Path 2), or `--var schema=<your_schema> --var endpoint_prefix=<your_prefix>` to every command (Path 1) |
| `lineage mismatch in state files` or `Unable to find dashboard [...]` | Deployed to another workspace before: use a fresh clone, or delete `.databricks/bundle/<target>/` (keep your `variable-overrides.json`) |
| `This dashboard has been modified remotely ...` | Path 1: add `--force` to `databricks bundle deploy`. Path 2: run `databricks bundle deploy -t full -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id> --force`, then `./deploy.sh` (answer `y` when it asks to change what is deployed). This drops workspace edits ([keep them](dashboard.md)) |
| Ask Genie: `Genie is unavailable due to incompatible SQL expressions ...` | Run DAILY, then publish the dashboard again (step 5) |
| `workspace_id ... does not match the connected workspace` | Delete the `workspace_id` line of your profile in `~/.databrickscfg` |
| `... does not support: deployment_history_shadow` | [Update the Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install#update) |
| A job task fails with a brief file or network error | Repair the run in **Jobs & Pipelines** |
| Dashboard doesn't show inside the app | An admin adds the app's address under Settings > Security > Embed dashboards ([Manage dashboard and Genie Agent embedding](https://docs.databricks.com/aws/en/ai-bi/admin/embed)). If the frame shows but stays empty, allow third-party cookies in the browser ([The embedded iframe is blank](https://docs.databricks.com/aws/en/dashboards/share/embedding/#the-embedded-iframe-is-blank)) |

> **Reference:** [Repair job failures](https://docs.databricks.com/aws/en/jobs/repair-job-failures) · [Embed a dashboard](https://docs.databricks.com/aws/en/dashboards/share/embedding/)
