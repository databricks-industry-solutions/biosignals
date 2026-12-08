#!/usr/bin/env bash
# Deletes the run history (the MLflow experiment) of ONE copy of the demo: a step of the full
# teardown in docs/teardown.md, run BEFORE `databricks bundle destroy`, because it reads the
# experiment's path from the SETUP job this copy deployed (its `mlflow_experiment` job parameter),
# not from the local settings.
#
#   ./remove-run-history.sh -t <no_app|full> -p <profile> [--var name=value ...] [--delete]
#
# (--var: the same values as your other bundle commands; not needed with a settings file.)
# Previews by default; deletes only with --delete. The preview makes every check below and prints
# what it would delete or keep, and why, and, when it would delete, the exact command that does.
#
# With --delete, it deletes the experiment only when it is sure the experiment belongs to this copy
# alone. Otherwise it keeps it, says why, and ends without an error, so the teardown can go on:
#   - this copy's SETUP job is not deployed (any more): kept; prints how to delete it by hand
#   - the path is the old shared name, .../biosignals-ecg12-afib (before each copy had its own
#     experiment, every copy of a user logged there): kept, other copies may use it
#   - a run in it that is not this copy's: kept. A run is this copy's when this SETUP job made it
#     (MLflow tags every run started inside a Databricks job with that job's id, tag
#     mlflow.databricks.jobID, mlflow/tracking/context/databricks_job_context.py in
#     github.com/mlflow/mlflow), or when it carries this copy's deployment tag
#     (common/config.py DEPLOYMENT_RUN_TAG, "<workspace id>:<bundle root path>", which an earlier
#     SETUP job of this copy, destroyed and deployed again, also wrote). The name is no proof: any
#     copy can point its mlflow_experiment at any name. A run with neither may be someone else's
#   - no such experiment, or it has no runs: nothing to delete
# Any other failure (for example no permission) stops the script with Databricks' message, with
# nothing deleted. After the delete, the experiment's folder is removed too, but only when it is
# exactly the folder the project's default creates, /Users/<you>/mlflow_experiments/biosignals, and
# it is then empty; any other folder, or one with anything else in it, stays (the delete is not
# recursive, so the workspace refuses a non-empty folder anyway).
# A deleted experiment can be restored for a limited time; it then comes back in the home folder of
# whoever deleted it (/Users/<you>/<name>, seen in a workspace test), not at its old path, so the
# script also prints the command that moves it back.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'USAGE'
Previews by default; deletes only with --delete. The preview makes the same checks, prints what
it would delete or keep, and why, and the command that deletes.

Usage: ./remove-run-history.sh -t TARGET -p PROFILE [--var name=value ...] [--delete]

  -t, --target TARGET     the copy's bundle target: no_app or full
  -p, --profile PROFILE   Databricks CLI profile of its workspace (~/.databrickscfg)
  --var name=value        a bundle variable, as on your other bundle commands (repeatable; not
                          needed when the settings are in .databricks/bundle/TARGET/variable-overrides.json)
  --delete                delete the run history (and its empty default folder) when the checks
                          pass; without it, nothing is deleted
  -h, --help              show this help
USAGE
}

TARGET="" PROFILE="" DELETE=0
BUNDLE_VARS=()
need_value() {
  [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || { echo "ERROR: $1 needs a value" >&2; usage >&2; exit 2; }
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--target) need_value "$@"; TARGET="$2"; shift 2 ;;
    -p|--profile) need_value "$@"; PROFILE="$2"; shift 2 ;;
    --var) need_value "$@"; BUNDLE_VARS+=(--var "$2"); shift 2 ;;
    --var=*) BUNDLE_VARS+=("$1"); shift ;;
    --delete) DELETE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n "$TARGET" && -n "$PROFILE" ]] || { echo "ERROR: give both -t and -p" >&2; usage >&2; exit 2; }
for cmd in databricks jq; do
  command -v "$cmd" >/dev/null || { echo "ERROR: '$cmd' is not on PATH (docs/quickstart.md, step 1)." >&2; exit 2; }
done

fail() { echo "ERROR: $*" >&2; echo "Nothing was deleted." >&2; exit 1; }
# A message, marked as a preview when nothing is being deleted (no --delete).
note() { if [[ $DELETE -eq 1 ]]; then echo "$*"; else echo "Preview: $*"; fi; }
keep() {
  if [[ $DELETE -eq 1 ]]; then echo "Kept your run history: $*"; else echo "Preview: would keep your run history: $*"; fi
  exit 0
}
err=$(mktemp)
trap 'rm -f "$err"' EXIT
# Runs a Databricks CLI command, its reply on stdout; on failure, fails with Databricks' message.
cli() {
  databricks "$@" -p "$PROFILE" 2>"$err" || fail "databricks $1 $2 failed. Databricks says: $(cat "$err")"
}
profile_arg=$(printf '%q' "$PROFILE")
# The MLflow run tag with the deployment's identity: common/config.py DEPLOYMENT_RUN_TAG (a test
# checks they match).
DEPLOYMENT_TAG="ecg12_afib.deployment_id"
by_hand="To delete it by hand: open Experiments in the workspace, find this copy's experiment (by default /Users/<you>/mlflow_experiments/biosignals/biosignals-ecg12-afib-<target>-<schema>), check that its runs are only this copy's, and delete it there."

# 1. This copy's SETUP job, from the deployment's state.
summary=$(cli bundle summary -t "$TARGET" ${BUNDLE_VARS[@]+"${BUNDLE_VARS[@]}"} -o json)
job_id=$(jq -r '.resources.jobs.ecg12_afib_setup.id // empty' <<<"$summary")
[[ -n "$job_id" ]] || keep "this copy's SETUP job (target $TARGET) is not deployed, so there is no way to tell which run history is this copy's. $by_hand"
if ! job=$(databricks jobs get "$job_id" -p "$PROFILE" -o json 2>"$err"); then
  grep -qiE 'does not exist|RESOURCE_DOES_NOT_EXIST' "$err" \
    && keep "this copy's SETUP job ($job_id) no longer exists, so there is no way to tell which run history is this copy's. $by_hand"
  fail "could not read this copy's SETUP job $job_id. Databricks says: $(cat "$err")"
fi

# 2. The experiment that job logs to, as deployed, without a leading /Workspace (the same folder;
# both forms are searched below), and this copy's bundle root path, from its deployment_id
# parameter "{{workspace.id}}:<bundle root path>" (the workspace id is filled in only when a job
# runs). The runs' tag is "<workspace id>:<bundle root path>"; an experiment and the jobs that log
# to it are in one workspace, so the root path is what tells copies apart.
param() { jq -r --arg name "$1" '[.settings.parameters[]? | select(.name == $name) | .default] | first // empty' <<<"$job"; }
experiment=$(param mlflow_experiment)
[[ -n "$experiment" ]] || fail "this copy's SETUP job $job_id has no mlflow_experiment parameter."
[[ "$experiment" != /Workspace/* ]] || experiment=${experiment#/Workspace}
deployment=$(param deployment_id)
root=""
[[ "$deployment" != "{{workspace.id}}:"?* ]] || root=${deployment#"{{workspace.id}}:"}
[[ "${experiment##*/}" != "biosignals-ecg12-afib" ]] \
  || keep "other copies may use it ($experiment is the name every copy shared before each copy got its own). $by_hand"
[[ "$experiment" != *"'"* ]] || keep "its name has a quote in it ($experiment), which this script does not handle. $by_hand"

# 3. Find it (deleted ones are not listed), under its name with or without /Workspace.
experiment_id=""
for name in "$experiment" "/Workspace$experiment"; do
  found=$(cli experiments search-experiments --filter "name = '$name'" --view-type ACTIVE_ONLY -o json)
  experiment_id=$(jq -r --arg name "$name" \
    '(if type == "array" then . else (.experiments // []) end) | map(select(.name == $name)) | first | .experiment_id // empty' <<<"$found")
  [[ -z "$experiment_id" ]] || break
done
if [[ -z "$experiment_id" ]]; then
  note "No run history to remove: $experiment does not exist (or was already deleted)."
  exit 0
fi

# 4. Its runs, deleted ones included: every one must be this copy's (this SETUP job's, or tagged
# with this copy's deployment).
me=$(cli current-user me -o json | jq -r '.userName // empty')
[[ -n "$me" ]] || fail "could not read your user name (databricks current-user me)."
default_folder="/Users/$me/mlflow_experiments/biosignals"
runs=$(cli experiments search-runs --json "$(jq -cn --arg id "$experiment_id" '{experiment_ids: [$id], run_view_type: "ALL"}')" -o json)
runs=$(jq -c 'if type == "array" then . else (.runs // []) end' <<<"$runs")
count=$(jq length <<<"$runs")
if [[ "$count" -eq 0 ]]; then
  note "No run history to remove: $experiment has no runs. Left as it is."
  exit 0
fi
others=$(jq -r --arg job "$job_id" --arg root "$root" --arg tag "$DEPLOYMENT_TAG" '
  def tag($key): [.data.tags[]? | select(.key == $key) | .value] | first;
  [.[] | select(tag("mlflow.databricks.jobID") != $job
                and ($root == "" or ((tag($tag) // "") | sub("^[^:]*:"; "")) != $root)) | .info.run_id]
  | join(", ")' <<<"$runs")
[[ -z "$others" ]] \
  || keep "$experiment has runs that are not this copy's: $others. They may be someone else's. If you are sure they are yours, delete it with: databricks experiments delete-experiment $experiment_id -p $profile_arg"
whose="all this copy's"

folder=${experiment%/*}
if [[ $DELETE -eq 0 ]]; then
  echo "Preview: would delete this copy's run history: $experiment (experiment id $experiment_id, $count runs, $whose), then the folder $default_folder if it holds it and is then empty. Nothing was deleted."
  rerun="./remove-run-history.sh -t $(printf '%q' "$TARGET") -p $profile_arg"
  for arg in ${BUNDLE_VARS[@]+"${BUNDLE_VARS[@]}"}; do rerun+=" $(printf '%q' "$arg")"; done
  echo "To delete it, run: $rerun --delete"
  exit 0
fi

# 5. Delete it.
cli experiments delete-experiment "$experiment_id" >/dev/null
echo "Deleted this copy's run history: $experiment (experiment id $experiment_id, $count runs)."
echo "To restore it (possible for a limited time):"
echo "  databricks experiments restore-experiment $experiment_id -p $profile_arg"
echo "It then comes back in your home folder (/Users/<you>/${experiment##*/}), not at its old path, so a"
echo "later setup would start a new, empty run history. To move it back after restoring it:"
echo "  databricks workspace mkdirs $(printf '%q' "$folder") -p $profile_arg && databricks experiments update-experiment $experiment_id --new-name $(printf '%q' "$experiment") -p $profile_arg"

# 6. Its folder, only when it is exactly the project default's folder (compared after collapsing
# repeated slashes, dropping a trailing one and the /Workspace prefix; a path with a . or ..
# component never matches) and it is now empty. Not recursive, so the workspace refuses a
# non-empty folder anyway. The run history is already deleted, so a problem here only warns.
normal=$(printf '%s' "$folder" | tr -s '/')
normal=${normal%/}
[[ "$normal" != /Workspace/* ]] || normal=${normal#/Workspace}
if [[ "/$normal/" == */./* || "/$normal/" == */../* || "$normal" != "$default_folder" ]]; then
  echo "Left the folder $folder: only $default_folder, the project's default, is ever removed."
  exit 0
fi
folder=$default_folder
if ! listing=$(databricks workspace list "$folder" -p "$PROFILE" -o json 2>"$err"); then
  echo "WARNING: left the folder $folder: could not list it. Databricks says: $(cat "$err")" >&2
  exit 0
fi
items=$(jq 'if type == "array" then length elif type == "object" then ((.objects // []) | length) else -1 end' <<<"${listing:-[]}" 2>/dev/null || echo -1)
if [[ "$items" == 0 ]]; then
  if databricks workspace delete "$folder" -p "$PROFILE" 2>"$err"; then
    echo "Removed the folder $folder: it was empty."
  else
    echo "WARNING: left the folder $folder: could not remove it. Databricks says: $(cat "$err")" >&2
  fi
elif [[ "$items" -gt 0 ]]; then
  echo "Left the folder $folder: it still holds $items other item(s)."
else
  echo "WARNING: left the folder $folder: unexpected reply when listing it: $listing" >&2
fi
