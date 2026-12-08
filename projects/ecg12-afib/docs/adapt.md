# Adapt it to your own project

[← ecg12-afib README](../README.md)

The [quickstart](quickstart.md) and [Deploy](deploy.md) deploy the demo as it is. To change it, work
on a copy of your own.

## Fork, clone and branch

Fork the repository ([Fork a repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo)),
clone your fork as in [quickstart Step 3](quickstart.md#step-3-download-the-code), and work on a
branch. Give your deployment its own `schema`, `endpoint_prefix` and (`full` target) `app_name`, for
example with one suffix on all three, so it doesn't touch another deployment; each user and target
already gets its own jobs and dashboard. [One schema per deployment](configuration.md#one-schema-per-deployment)
lists what has to differ between two deployments.

## What you can adapt, and where

- Data: the made-up ECGs come from [`common/ecg_signal_gen.py`](../common/ecg_signal_gen.py)
  (rhythm classes, heart-rate ranges); `workflow/01_generate_training_data.py` writes them to the
  training table. To train on your own ECGs or a public dataset instead, write them to the same table
  with the same columns (`rhythm_label`: 0 normal, 1 AFib, 2 other):
  - Public datasets: for example [PTB-XL](https://physionet.org/content/ptb-xl/) (21,799 labelled
    10-second 12-lead ECGs; Creative Commons Attribution 4.0 licence), or others listed by
    [PhysioNet](https://physionet.org/about/database/). Check each dataset's licence first.
  - The models take 12 leads × 2,500 samples (10 seconds at 250 Hz): resample to match (PTB-XL comes
    at 500 Hz and 100 Hz).
  - Real patient ECGs are protected health information: use only a workspace approved for them.
  - Databricks docs: [Ingest data](https://docs.databricks.com/aws/en/ingestion/),
    [Volumes](https://docs.databricks.com/aws/en/volumes/) (for raw files),
    [Tables](https://docs.databricks.com/aws/en/tables/).
- Names, training settings and gate thresholds: [`common/config.py`](../common/config.py)
  (`TRAIN_PARAMS`, `VALIDATION_THRESHOLDS`). The app keeps a copy of `common/` in
  `app/src/ecg_demo_react/backend/common/`: change both (a test checks they match).
- Models and the gate: `workflow/02_train_arr_model.py`, `workflow/03_train_afib_model.py`,
  `workflow/04_validate_and_promote.py`. Databricks docs:
  [Deep learning](https://docs.databricks.com/aws/en/machine-learning/train-model/deep-learning),
  [MLflow on Databricks](https://docs.databricks.com/aws/en/mlflow/),
  [Models in Unity Catalog](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/),
  [Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving/).
- Jobs (tasks, compute, the DAILY schedule): `resources/ecg12_afib_setup.job.yml`,
  `resources/ecg12_afib_daily.job.yml`. Databricks docs:
  [Lakeflow Jobs](https://docs.databricks.com/aws/en/jobs/),
  [Bundle resources](https://docs.databricks.com/aws/en/dev-tools/bundles/resources).
- Dashboard: `dashboards/build_ecg_demo_dashboard.py`: edit it, re-run it and commit the JSON it
  writes. [Dashboard](dashboard.md) covers edits made in the workspace instead, and the
  `embed_credentials` setting for real data. Or build your own dashboard on the same tables.
  Databricks docs: [Dashboards](https://docs.databricks.com/aws/en/dashboards/),
  [Dashboard tutorials](https://docs.databricks.com/aws/en/dashboards/tutorials/).
- App: [app/README.md](../app/README.md). Databricks docs:
  [Get started with Databricks Apps](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/get-started).

Run the tests before you redeploy: `dev/tests/run_tests_python311.sh`. New ECG classifiers or
real-world inputs belong in projects of their own ([Future work](future-work.md)).

## Where to edit

You can edit in two places: the clone on your computer, or a Git folder in your workspace (a copy of
your fork inside Databricks; [Databricks Git folders](https://docs.databricks.com/aws/en/repos/)).

**Deploy from one place only.** For each deployment, deploy from either A or B, never both:

- **A. The clone on your computer**, with the Databricks CLI, as in these docs
  ([Path 1](deploy.md#path-1-jobs-and-dashboard) or [Path 2](deploy.md#path-2-everything-including-the-app)).
- **B. The Git folder in your workspace**, with the bundle editor's deploy button (Path 1 only).
  Databricks docs:
  [Deploy bundles and run workflows from the workspace](https://docs.databricks.com/aws/en/dev-tools/bundles/workspace-deploy),
  [Collaborate on bundles in the workspace](https://docs.databricks.com/aws/en/dev-tools/bundles/workspace).

Why: A and B both deploy as you to the same target, so they update the same jobs and dashboard,
whatever their settings say. The last deploy wins: its code and its settings file decide what the
jobs run and where they write. Each place has its own settings file, which isn't in Git: if the two
differ (for example in `schema`), a deploy from the other place moves the deployment to those
names; it doesn't add a second one.

**To edit in the Git folder but deploy from your computer:**

```mermaid
%%{init: {'theme':'neutral'}}%%
flowchart LR
  gf["Git folder<br/>in your workspace<br/>(edit)"]
  fork[("your fork on GitHub<br/>(your branch)")]
  clone["clone<br/>on your computer"]
  dep["your deployment<br/>jobs · dashboard · app"]
  gf -- "1. commit, push" --> fork
  fork -- "2. fetch, switch, pull" --> clone
  clone == "3. deploy (CLI)" ==> dep
  gf -. "no deploy from here" .-> dep
  linkStyle 3 stroke:#c62828
```

1. In the Git folder in your workspace: commit and push your branch
   ([Create and manage Git folders](https://docs.databricks.com/aws/en/repos/git-operations-with-repos)).
2. In the clone on your computer (the same folders as the Git folder, since both are copies of
   your fork): `git fetch`, `git switch <branch>`, `git pull`.
3. Deploy from `projects/ecg12-afib` in the clone ([Path 1](deploy.md#path-1-jobs-and-dashboard) or
   [Path 2](deploy.md#path-2-everything-including-the-app)).

<details>
<summary>Using a Git folder and a clone together? Two things to check (click to expand)</summary>
<ul>
<li>Keep <code>catalog</code>, <code>schema</code> and <code>endpoint_prefix</code> the same in both settings files.</li>
<li>Fixes made in the workspace, for example by <a href="https://docs.databricks.com/aws/en/genie-code/">Genie Code</a>,
stay there until you commit, push and pull them. A settings file it writes is never carried over, and
its values are guesses: check them first.
<a href="https://docs.databricks.com/aws/en/genie-code/genie-code-cli">Genie Code CLI</a> edits the clone's
files directly instead (not tried with this project).</li>
</ul>
</details>

## Using a coding agent

The repo carries a skill for coding agents,
[`.agents/skills/ecg12-afib/SKILL.md`](../../../.agents/skills/ecg12-afib/SKILL.md) (with the same
file in `.claude/skills/` for Claude Code), and a root [`AGENTS.md`](../../../AGENTS.md) that points
to it. The skill sends the agent to these docs and has it ask for your profile, catalog and
warehouse, show `bundle plan`, and ask before it deploys or deletes anything.

The skill uses the open [Agent Skills](https://agentskills.io/) format, so agents that support it
use the same file:

- **Codex, Cursor, GitHub Copilot, Gemini CLI, OpenCode, Goose and Genie Code CLI:** they read
  `.agents/skills/`, the folder the format recommends for every tool. Open or start them in your
  clone.
- **Claude Code:** it reads the copy in `.claude/skills/`.
- **Genie Code in the workspace:** in a Git folder of your fork, open **Customizations > Skills >
  New > Add from workspace folder** and pick the Git folder's `.agents/skills/` folder, the parent
  of the skill's folder ([Extend Genie Code with agent skills](https://docs.databricks.com/aws/en/genie-code/skills)).
  Each user adds it once. Genie Code reads `AGENTS.md` without any setup.

So far only Claude Code has been tried with this project's skill.

## Redeploying after a change

Redeploy with the same target, profile and settings: every resource updates in place and keeps its
ID, and the app keeps its endpoint permissions.

| What changed | What to run |
|---|---|
| Notebooks or `common/` code | `databricks bundle deploy`. The next job run uses the new code. |
| App code (`full`) | `databricks bundle deploy -t full` (it rebuilds the app), then `databricks bundle run ecg12_afib_app` |
| Training or model code | Redeploy, then run the SETUP job. `champion` moves only if both models pass the gate. |
| Catalog or schema | Simplest: remove the copy first ([Teardown](teardown.md)), then set it up again with the new names. To move it instead, change `endpoint_prefix` and (`full`) `app_name` with it, with one suffix ([One schema per deployment](configuration.md#one-schema-per-deployment)), e.g. `biosignals_v2`, `bio_ecg12_v2`, `ecg12-demo-v2`. Redeploy, then run SETUP: a deploy moves the jobs and dashboard to the new schema, but only SETUP sets up the endpoints and their logging there. The model names follow the schema. Changing `app_name` on a deployed `full` target replaces the app: the next deploy deletes the old app and creates one with the new name (`bundle plan` shows `recreate apps.ecg12_afib_app`), with a new address and a new service principal. Re-run `deploy.sh`, or its steps 7 to 9 ([What deploy.sh does](architecture.md#what-deploysh-does)), for endpoint access and the embedding allowlist. Then tear down the old schema ([Teardown](teardown.md)). |
| Anything the dashboard shows | Publish the dashboard again: **Publish** on the dashboard, or the last two commands of [Path 1](deploy.md#path-1-jobs-and-dashboard) |

Re-running `deploy.sh` also works, but retrains both models. To start over instead:
[Start fresh without a full teardown](teardown.md#start-fresh-without-a-full-teardown).
