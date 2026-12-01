# ECG/AFib triage on 12-lead ECGs

> **Not for clinical use as provided.** Synthetic data only; any clinical use would need your own
> clinical validation and regulatory approval. See the [disclaimer](../../README.md#disclaimer).

Two models screen synthetic 12-lead electrocardiograms (ECGs): an arrhythmia (ARR) model flags
abnormal ones, and an atrial fibrillation (AFib) model classifies the flagged ones. The project
runs the whole model cycle on Databricks: generate training data, train, check the models on
held-out data, promote, serve, score a daily batch, and monitor.

**Maintainer:** May Merkle-Tan ([@hengrumay](https://github.com/hengrumay)).

**Contributors:** May Merkle-Tan ([@hengrumay](https://github.com/hengrumay)). See
[Contributing](../../README.md#contributing).

![Lead II rhythm strips for the three synthetic rhythms](docs/images/lead_ii_rhythm_strips.png)

## What's in it

| Part | What it does |
|---|---|
| Setup job | Generates training data, trains both models (small PyTorch networks, serverless GPU), checks them on held-out data, promotes them only if both pass, and serves them on two Model Serving endpoints |
| Daily job | Scores a simulated incoming batch with the same promoted models |
| Databricks App | Live triage: reads in a 12-lead ECG with a synthetic patient record and sends it to the endpoints |
| AI/BI dashboard | Batch results and live endpoint traffic, also embedded in the app |

Names, settings and validation thresholds live in [`common/config.py`](common/config.py); the data
in [`common/ecg_signal_gen.py`](common/ecg_signal_gen.py). Swap the data, the models or the rhythm
classes and the same cycle still applies.

## Quick start

`catalog` and `warehouse_id` are required; every setting is in
[Configuration](docs/configuration.md). Give each deployment its own `schema`
(`--var schema=<schema>`, default `biosignals`): the jobs stop rather than write into a schema
another deployment owns ([One schema per deployment](docs/configuration.md#one-schema-per-deployment)).
Instead of `--var` on every bundle command, you can copy
[`variable-overrides.example.json`](variable-overrides.example.json) to
`.databricks/bundle/<target>/variable-overrides.json` and fill it in
([Variables in a file](docs/configuration.md#variables-in-a-file-instead-of-command-line-flags)); `deploy.sh` reads
the same file for the `full` target, and its options win over it.

```bash
cd projects/ecg12-afib

# Jobs + dashboard (no local build)
databricks bundle deploy -p <profile> --var catalog=<catalog> --var warehouse_id=<id>
databricks bundle run ecg12_afib_setup -p <profile> --var catalog=<catalog> --var warehouse_id=<id>

# Everything, including the app (needs apx 0.3.8, uv, jq: see Prerequisites in docs/deploy.md)
./deploy.sh -p <profile> --catalog <catalog> --warehouse-id <id>
```

The dashboard's Ask Genie works once the dashboard has been published again after the DAILY job's
first run: `deploy.sh --run-daily` does both; otherwise see [Ask Genie](docs/dashboard.md).

The setup job takes about 30 to 60 minutes (GPU training, then endpoint creation). The project
creates billable resources; see [Cost](docs/deploy.md#cost) and [Teardown](docs/teardown.md).

New to the Databricks CLI? The [quickstart](docs/quickstart.md) walks through every step on macOS
and Windows, from installing the tools to removing the demo.

## More detail

| Page | What it covers |
|---|---|
| [How it works](docs/architecture.md) | A sketch of the workflows, folder layout, notebooks and jobs, batch vs live scoring |
| [Model lifecycle](docs/model-lifecycle.md) | Challenger, validation gate, champion; thresholds and evaluation charts |
| [Data](docs/data.md) | The synthetic 12-lead signal and patient record |
| [Dashboard](docs/dashboard.md) | Dashboard sections and the tables behind them |
| [Quickstart](docs/quickstart.md) | Step-by-step deploy for macOS and Windows: tools, login, deploy, checks, teardown |
| [Deploy](docs/deploy.md) | The deploy paths, permissions and cost |
| [Configuration](docs/configuration.md) | Every bundle variable, the variables file, the expiry tag, one schema per deployment, where the MLflow runs go |
| [Teardown](docs/teardown.md) | Removing a deployment: ownership check, then the bundle, endpoints, models and tables |
| [Express deployment](docs/express-deployment.md) | How the serving endpoints can start without a container image build, and how to check it |
| [App](app/README.md) | Building the app |
| [Developer tools](dev/README.md) | Analysis scripts and optional local checks |
| [Changelog](CHANGELOG.md) | Notable changes, and what to do when upgrading |
| [Future work](docs/future-work.md) | Ideas not built yet |
| [Third-party licenses](docs/third-party-licenses.md) | Packages, versions, licenses and sources |
