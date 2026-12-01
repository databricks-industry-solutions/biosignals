# Model lifecycle

[← ecg12-afib README](../README.md)

## Model lifecycle: challenger → validation gate → champion

The training notebooks read the `train` and `val` splits of `training_data_12l` (persisted by `01_`)
at one Delta version, train once with the fixed `TRAIN_PARAMS` (no hyperparameter search), log
everything to MLflow (all settings and the dataset identity as params; `train_loss`, `val_loss`,
`val_accuracy` per epoch; `final_val_*` metrics; tags; the pyfunc model with signature and input
example), and register a new UC model version with the alias **`challenger`**. They never touch
`champion`. Their runs, and the gate's below, all go to one MLflow experiment, the bundle variable
`mlflow_experiment` (default `/Users/<deployer>/mlflow_experiments/biosignals/biosignals-ecg12-afib`), which `bundle destroy`
leaves in place, so the run history accrues across redeploys ([Where the MLflow runs
go](configuration.md#where-the-mlflow-runs-go) has the default and how to change it; how it is set up is
[below](#how-the-mlflow-experiment-is-set-up)).

`04_validate_and_promote` scores each challenger on the **`holdout`** split, which the training
notebooks never read, at the Delta version the challenger was trained beside, and checks
`VALIDATION_THRESHOLDS` (`common/config.py`):

| Model | Hold-out thresholds (default) |
|---|---|
| `bio_ecg12_arr` | accuracy ≥ 0.95, ROC AUC (area under the receiver operating characteristic curve) ≥ 0.98, sensitivity ≥ 0.97 (a missed abnormal never reaches the AFib model), specificity ≥ 0.90 |
| `bio_ecg12_afib` | accuracy ≥ 0.95, ROC AUC ≥ 0.98, sensitivity ≥ 0.95, share of Other (sinus tachycardia) called AFib ≤ 0.05 |

Both must pass or neither is promoted: on a pass `champion` moves to both challengers (if the second
move fails, the first is put back) and then `challenger` is cleared, so after a pass each model shows
only `@champion`. On a failure nothing moves, `challenger` stays on the failed version (tagged
`gate_result=failed`, and `validation_status=invalid` if it missed its own thresholds) for
inspection, the task fails with the reasons and `05_` never runs. So `challenger` = a candidate
awaiting (or that failed) the gate, `champion` = what is served and batch-scored. With no
`challenger` at all (re-running `04_` alone after a pass) `04_` exits cleanly with a note. The
outcome is recorded in an MLflow run and as tags on each challenger version (`validation_status`,
`gate_result`, `holdout_*`). Aliases are lowercase (`champion`, `challenger`), as Unity Catalog
stores them.

**A model that was not retrained is re-checked at its `champion`** beside the retrained one, so the
pair is always gated together. That version keeps serving whatever the gate decides, so the gate
leaves its version tags as the gate that promoted it wrote them: a failed gate never tags a
still-serving champion `invalid` or `failed`. The re-check is recorded in the gate's MLflow run
(`<model>.candidate_alias` = `champion`, its hold-out metrics and evaluation artifacts), and if
the champion itself misses the thresholds (for example after you raised them) the failure message
names it as the serving champion, not retrained, so you can retrain it or review the thresholds.

**Tag values and tag policies.** A Unity Catalog tag policy can restrict the values a tag key may
take, and Unity Catalog then rejects any other value on a model version. The gate writes
`validation_status` only as `valid` / `invalid` (this model against its own thresholds), the values
such a policy on that key typically allows, and `gate_result` as `passed` / `failed` (both models,
the result that decides promotion). The training notebooks write no `validation_status`: until the
gate runs, the `challenger` alias is what marks a version as awaiting validation. If your workspace
has a tag policy on another key the notebooks write (check with
`databricks tag-policies list-tag-policies -p <profile>`), add it to `GOVERNED_TAG_VALUES` in
`dev/tests/conftest.py`: the local tests then fail when a notebook could write a value it does not
allow.

**Evaluation artifacts.** From the same hold-out scores (no second scoring pass), the gate run logs
per model under `holdout_eval/<model>/`: `confusion_matrix.png` + `confusion_matrix.json` (true class
x the model's call, raw counts, and the call per true rhythm), `roc_curve.png` (receiver operating
characteristic: true-positive vs false-positive rate over every threshold, with the area under it,
ROC AUC), `pr_curve.png` (precision vs recall, with the average precision), each with the operating
point of the production rule, `per_class_metrics.json` (precision, recall, F1, support per class)
and a `README.md`; each model version gets a `holdout_eval_artifacts` tag pointing there. Each
training run also logs the model's layer table, `model_architecture.md` (output shape and learned
parameters per layer; 10,514 in total), and `n_parameters`. Plots: `common/eval_plots.py`, in the
same white style as `common/ecg_plots.py`.

**Why the metrics sit near 1.0.** The synthetic rhythms are close to separable by design. Heart
rate alone nearly separates triage: NSR is drawn at 60–100 bpm, AFib and Other at 100–160 bpm, so
one heart-rate cut-off (about 95 bpm) calls about 99 % of ECGs right (99.7 % of the training
dataset), not all, because AFib's irregular beats measure below 100 bpm for about 2–5 % of AFib
ECGs. Beat-to-beat irregularity separates AFib (RR intervals vary by about 20 % in AFib, about 3 % in sinus
rhythm), and AFib also differs in more than rhythm (no P waves, f-waves, more beat-to-beat
amplitude scatter).
Validation and hold-out metrics therefore sit near ceiling (about 1.0). This is a clean synthetic
showcase of the MLOps (machine-learning operations) cycle, not a hard ML problem, and the
thresholds are engineering floors for this data, not clinical criteria. For the same reason the
evaluation artifacts look near-perfect (an almost diagonal confusion matrix, ROC and
precision-recall curves in the top corners): they show the evaluation-artifact workflow on clean
synthetic data, not skill on a hard problem, and every figure says so in its caption.

## How the MLflow experiment is set up

The default and how to change it are in [Where the MLflow runs go](configuration.md#where-the-mlflow-runs-go).

**How it is created.** The default,
`/Users/${workspace.current_user.userName}/mlflow_experiments/biosignals/biosignals-ecg12-afib`,
resolves at deploy to a project subfolder of the home folder of whoever deploys (a user's email,
or a service principal's application id), so it does not clutter the top of the home folder.
Before their first run, the notebooks make it the active experiment with `common/tracking.py`,
which creates what is missing: first the parent folder (the workspace `mkdirs` call, which also
creates the intermediate folders: the home folder, `mlflow_experiments` and `biosignals`), then the
experiment. The folder step is what makes the default work for an identity without a home folder:
`mlflow.set_experiment` creates a missing experiment but not a missing folder ("Parent directory
... does not exist"), and a service principal can have no home folder yet. The helper also creates
the experiment itself, because `02_` and `03_` start in parallel: if both create it at once,
MLflow's `set_experiment` hands the losing task the experiment without making it active, and that
task's run would land in its notebook's own experiment. The registered models still go to Unity
Catalog (`mlflow.set_registry_uri("databricks-uc")`): the experiment holds the runs, Unity Catalog
the model versions, and each version links back to the run that logged it.

**Why it is not a bundle resource.** `bundle destroy` leaves it, so run history accrues across
redeploys and a version in Unity Catalog never points at a deleted run. (Without the variable, each
notebook would log to its own experiment inside the bundle's folder, which `bundle destroy`
deletes.) The DAILY job starts no runs, so it does not take the variable.

**Telling shared runs apart.** One experiment per deployer, by default: your `no_app` and `full`
targets, and deployments to different schemas, share it. Their runs stay distinguishable: each
training run's `model_name` tag is the full `<catalog>.<schema>.<model>` name, and each gate run's
`<model>.holdout_table` parameter names the `<catalog>.<schema>` it read.

**Why the home folder is the default, not `/Shared`.** The home folder belongs to the identity
that deploys and runs the jobs, so it normally can create it (unless the workspace's folder
permissions forbid it) and nobody else's runs land there; it is also where the bundle itself
deploys (`/Workspace/Users/<you>/.bundle/...`). A `/Shared/...` default would put every deployer's
runs in one experiment, and whether an identity may create folders in `/Shared` is up to the
workspace's admins.
