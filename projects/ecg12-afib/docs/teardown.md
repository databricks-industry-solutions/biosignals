# Teardown

[← ecg12-afib README](../README.md)

## Start fresh without a full teardown

To start over and keep everything else (the tables, registered models, serving endpoints and run
history): run `databricks bundle destroy`, then deploy again with the same user, target and
settings. Destroy removes only the jobs, the dashboard, (`full`) the app, and the bundle's folder.
The jobs reuse the schema, and the new runs join the same run history.

- **New IDs:** the jobs and the dashboard come back with new IDs. Update anything that points at
  the old ones, and publish the dashboard again.
- **`full`:** destroy also deletes the app and its endpoint permissions. Redeploy with `deploy.sh`,
  which grants them again; a plain `bundle deploy -t full` does not.
- **Same user and target only:** any other deployment finds another owner in the schema and stops
  before writing. To change names or target, do a full teardown (below) first.
- **Run history:** a later full teardown still deletes it. If it cannot tell that every run is this
  copy's, it keeps it and prints the command to delete it.
- **An app added by hand**, outside the bundle, stays. Remove it with
  `databricks apps delete <app-name>`, always with the name: without one, inside the project
  folder, the command removes everything the bundle deployed.

## Full teardown

Removes everything this copy of the demo created. The model and table names are the same in every
copy, so first check that the schema is yours: the jobs record its owner in
`<catalog>.<schema>.ecg12_afib_deployment`. Run the steps in order, in one terminal. The commands
need bash or zsh (macOS, Linux, or WSL on Windows) and `jq`
([quickstart step 1](quickstart.md#step-1-install-the-tools-once)).

If this copy wrote to more than one schema, run the steps once for each schema this lists:

```sql
SELECT table_catalog, table_schema FROM system.information_schema.tables
WHERE table_name = 'ecg12_afib_deployment'
```

**1. Check the schema's owner** (reads only; needs `CAN_USE` on the warehouse and `SELECT` on the
table). It prints `OK` or `STOP`. `biosignals` is the default schema: write yours instead if you
changed it.

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
P=<profile>; T=<no_app|full>; CATALOG=<catalog>; SCHEMA=biosignals; WH=<warehouse-id>
VARS=(-t "$T" -p "$P" --var "catalog=$CATALOG" --var "schema=$SCHEMA" --var "warehouse_id=$WH")
UC="$CATALOG.$SCHEMA"
ROOT=$(databricks bundle validate "${VARS[@]}" -o json | jq -r .workspace.root_path)
MINE="$(databricks metastores current -p "$P" -o json | jq -r .workspace_id):$ROOT"
OWNER=$(databricks api post /api/2.0/sql/statements -p "$P" --json "$(jq -n --arg wh "$WH" --arg t "$UC.ecg12_afib_deployment" \
  '{warehouse_id: $wh, wait_timeout: "50s", statement: "SELECT DISTINCT deployment_id FROM \($t)"}')" \
  | jq -r '[.result.data_array[]?[0]] | join(",")')
if [ "$OWNER" = "$MINE" ]; then echo "OK: $UC belongs to this deployment ($MINE)"
else echo "STOP: $UC belongs to '${OWNER:-no deployment}', not to this deployment ($MINE): delete nothing in it"; fi
```

On `STOP`, delete nothing in that schema (steps 4 and 5). Steps 2, 3 and 6 are still safe: they
remove only this copy's own things.

**2. Optional: delete this copy's run history (preview first).** The run history is this copy's
MLflow experiment. Do it before step 3: the script finds it through this copy's SETUP job, which
step 3 removes.

```bash
./remove-run-history.sh "${VARS[@]}"
```

**This only previews: it deletes nothing.** It prints what it would delete or keep, and why.
To delete, run the same command with `--delete` added:

```bash
./remove-run-history.sh "${VARS[@]}" --delete
```

- It deletes the run history only when every run in it is this copy's. Otherwise it keeps it and
  says why, for example `Kept your run history: other copies may use it`.
- It then removes the default folder `/Users/<you>/mlflow_experiments/biosignals`, only if that
  folder is left empty.
- It prints the command to restore the run history (possible for a limited time):
  `databricks experiments restore-experiment <id> -p <profile>`. A restored run history comes back
  in your home folder, so the script also prints the command that moves it back to its old path.
- If it ends with `ERROR`, stop and fix that first.

**3. Remove what the bundle created** (the jobs, the dashboard and (`full`) the app). It asks you to
confirm; in a script, add `--auto-approve`:

```bash
databricks bundle destroy "${VARS[@]}"
```

**4. Only after `OK`: delete this copy's endpoints and models.** The loop deletes each
endpoint only if it serves your own `<catalog>.<schema>` model (endpoint names are workspace-wide).

```bash
PREFIX=<endpoint_prefix>
# Every model the endpoint serves or is about to serve (current + pending config, incl. the
# legacy served_models field): delete it only if that is exactly this deployment's model.
SERVED='[(.config, .pending_config) | select(. != null)
         | ((.served_entities // [])[].entity_name, (.served_models // [])[].model_name)]
        | map(select(. != null)) | unique | join(",")'
for pair in arr:bio_ecg12_arr afib:bio_ecg12_afib; do
  e="${PREFIX}_${pair%%:*}"; want="$UC.${pair#*:}"
  got=$(databricks serving-endpoints get "$e" -p "$P" -o json | jq -r "$SERVED")
  if [ "$got" = "$want" ]; then databricks serving-endpoints delete "$e" -p "$P"
  else echo "Not deleting $e: it serves '$got', not '$want'"; fi
done
# A registered model can be deleted only once its versions are gone.
for m in bio_ecg12_arr bio_ecg12_afib; do
  for v in $(databricks model-versions list "$UC.$m" -p "$P" -o json \
      | jq -r '(if type == "array" then . else .model_versions end)[]?.version'); do
    databricks model-versions delete "$UC.$m" "$v" -p "$P"
  done
  databricks registered-models delete "$UC.$m" -p "$P"
done
```

**5. Only after `OK`: drop the tables:** `training_data_12l`, `batch_data_12l_*`,
`arr_triaged_12l_*`, `arr_triage_history_12l`, `dailyOrweekly_arr_afib_inference_12l`,
`bio_ecg12_*_payload`, then `ecg12_afib_deployment` last.

- If the schema holds nothing else, drop it whole instead: `databricks schemas delete "$UC" --force -p "$P"`
  (a SQL `DROP SCHEMA ... CASCADE` does not work on every warehouse type). To check what it holds
  (reads only; after step 4 no models should be left):

  ```bash
  for kind in tables volumes functions; do echo "$kind:"; databricks "$kind" list "$CATALOG" "$SCHEMA" -p "$P" -o json \
    | jq -r '(if type == "array" then . else (.tables // .volumes // .functions // []) end)[]?.name'; done
  echo "models:"; databricks registered-models list --catalog-name "$CATALOG" --schema-name "$SCHEMA" -p "$P" -o json \
    | jq -r '(if type == "array" then . else (.registered_models // []) end)[]?.name'
  ```
- Finally, a workspace admin removes the app's address under Settings > Security > Embed dashboards
  ([Manage dashboard and Genie Agent embedding](https://docs.databricks.com/aws/en/ai-bi/admin/embed)).
  Skip this if you'll deploy an app with the same name again: its address stays the same.

**6. Last: remove this copy's bundle folder** in your workspace. Step 3 removes it, but `bundle
validate` and `bundle plan` make it again (empty), so run no other `bundle` command after this:

```bash
if reply=$(databricks workspace get-status "$ROOT" -p "$P" 2>&1); then
  databricks workspace delete "$ROOT" --recursive -p "$P" && echo "Removed $ROOT"
elif [[ "$reply" == *RESOURCE_DOES_NOT_EXIST* || "$reply" == *"doesn't exist"* || "$reply" == *"does not exist"* ]]; then
  echo "Nothing to remove: $ROOT is already gone"
else echo "$reply"; echo "STOP: could not check $ROOT (message above): fix that, then run this step again"; fi
```
