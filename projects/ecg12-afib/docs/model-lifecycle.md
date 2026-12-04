# Model lifecycle

[← ecg12-afib README](../README.md)

## Model lifecycle: challenger → validation gate → champion

```mermaid
%%{init: {'theme':'neutral'}}%%
flowchart LR
  data[("training_data_12l<br/>train · val · holdout")]
  train["02_ / 03_<br/>train"]
  reg["new model version<br/>@challenger"]
  gate{"04_ gate<br/>holdout,<br/>both models"}
  champ["@champion<br/>moves to both"]
  fail["nothing moves;<br/>05_ doesn't run"]
  serve["05_ serves @champion<br/>(live path)"]
  batch["07_ / 08_ load @champion<br/>(batch path)"]
  mlflow[("MLflow experiment")]
  data --> train --> reg --> gate
  gate -->|both pass| champ
  gate -->|either fails| fail
  champ --> serve
  champ --> batch
  train -. runs .-> mlflow
  gate -. runs .-> mlflow
  classDef ok fill:#ffffff,stroke:#0b5cad,stroke-width:2px
  classDef bad fill:#ffffff,stroke:#b3261e,stroke-width:2px
  class champ ok
  class fail bad
```

The two models are an arrhythmia (ARR) triage model, `bio_ecg12_arr`, and an atrial fibrillation
(AFib) classifier, `bio_ecg12_afib`, for 12-lead electrocardiograms (ECGs). The training
notebooks read the `train` and `val` splits of `training_data_12l` at one Delta version, train once
with the fixed `TRAIN_PARAMS` (no hyperparameter search), log settings, per-epoch losses and
metrics and the model to MLflow, and register a new Unity Catalog model version with the alias
**`challenger`**. They never touch `champion`. Their runs, and the gate's, go to one MLflow
experiment ([Where the MLflow runs go](configuration.md#where-the-mlflow-runs-go)).

`04_validate_and_promote` scores each challenger on the **`holdout`** split, which the training
notebooks never read, at the same table version the challenger was trained on, and checks
`VALIDATION_THRESHOLDS` (`common/config.py`):

| Model | Hold-out thresholds (default) |
|---|---|
| `bio_ecg12_arr` | accuracy ≥ 0.95, ROC AUC (area under the receiver operating characteristic curve) ≥ 0.98, sensitivity ≥ 0.97 (a missed abnormal never reaches the AFib model), specificity ≥ 0.90 |
| `bio_ecg12_afib` | accuracy ≥ 0.95, ROC AUC ≥ 0.98, sensitivity ≥ 0.95, share of Other (sinus tachycardia) called AFib ≤ 0.05 |

Both must pass or neither is promoted:

- **On a pass,** `champion` moves to both challengers and `challenger` is cleared, so each model
  shows only `@champion`.
- **On a failure,** nothing moves. `challenger` stays on the failed version (tagged
  `gate_result=failed`, and `validation_status=invalid` if it missed its own thresholds) for
  inspection, the task fails with the reasons and `05_` never runs.
- **With no `challenger` at all** (re-running `04_` alone after a pass), `04_` exits cleanly.

So `challenger` = a candidate awaiting (or that failed) the gate, `champion` = what is served and
batch-scored. The outcome is in the gate's MLflow run and in tags on each challenger version
(`validation_status`, `gate_result`, `holdout_*`).

**A model that was not retrained is re-checked at its `champion`,** so the pair is always gated
together. Its tags stay as they were (it keeps serving whatever the gate decides); if it misses the
thresholds, the failure message names it as the serving champion.

**Tag policies.** If your workspace has a tag policy on a key the notebooks write (check with
`databricks tag-policies list-tag-policies -p <profile>`), add it to `GOVERNED_TAG_VALUES` in
`dev/tests/conftest.py`: the local tests then fail when a notebook could write a value it does not
allow.

**Evaluation artifacts.** The gate run logs a confusion matrix, ROC and precision-recall curves and
per-class metrics per model under `holdout_eval/<model>/` (the model version's
`holdout_eval_artifacts` tag points there). Each training run also logs the model's layer table,
`model_architecture.md` (10,514 learned parameters in total).

**Why the metrics sit near 1.0.** The synthetic rhythms are close to separable by design
([Data](data.md)): heart rate alone calls about 99 % of ECGs right for triage (one cut-off near
95 beats per minute), and beat-to-beat irregularity separates AFib. This is a clean showcase of the
MLOps (machine-learning operations) cycle, not a hard problem: the thresholds are engineering floors
for this data, not clinical criteria, and every figure says so.

## How the MLflow experiment is set up

The default and how to change it: [Where the MLflow runs go](configuration.md#where-the-mlflow-runs-go).

**How it is created.** Before their first run, the notebooks make it the active experiment with
`common/tracking.py`, which creates any missing folders and the experiment. The model versions go to
Unity Catalog, each linked back to the run that logged it.

**Why it is not a bundle resource.** `bundle destroy` leaves it, so run history accrues across
redeploys and a model version never points at a deleted run.

**Telling shared runs apart.** Each training run's `model_name` tag is the full
`<catalog>.<schema>.<model>` name, and each gate run's `<model>.holdout_table` parameter names the
`<catalog>.<schema>` it read.

**Why the home folder is the default, not `/Shared`:** the deployer can normally create folders
there and nobody else's runs land there; folders in `/Shared` are up to the workspace's admins.
