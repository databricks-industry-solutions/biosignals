# Teardown

[← ecg12-afib README](../README.md)

## Start fresh without a full teardown

To start over but keep the tables, registered models, serving endpoints and MLflow experiment: run
`databricks bundle destroy`, then deploy again with the same user, target and settings. Destroy
removes only the jobs, the dashboard, (`full`) the app, and the bundle's folder. The jobs reuse
the schema.

- **New IDs:** the jobs and the dashboard come back with new IDs. Update anything that points at
  the old ones, and publish the dashboard again.
- **`full`:** destroy also deletes the app and its endpoint permissions. Redeploy with `deploy.sh`,
  which grants them again; a plain `bundle deploy -t full` does not.
- **Same user and target only:** any other deployment finds another owner in the schema and stops
  before writing; deploy it into a new schema.
- **Side by side instead** (for example, to compare versions): give the new deployment its own
  schema, `endpoint_prefix` and app name
  ([One schema per deployment](configuration.md#one-schema-per-deployment)), and tear the old one
  down later.
- **An app added by hand**, outside the bundle, stays. Remove it with
  `databricks apps delete <app-name>`, always with the name: without one, inside the project
  folder, the command removes everything the bundle deployed.

## Full teardown

The model and table names are the same in every deployment, so first check that the schema is
yours: the jobs record its owner in `<catalog>.<schema>.ecg12_afib_deployment`. The commands need
bash or zsh (macOS, Linux, or WSL on Windows) and `jq`
([quickstart step 1](quickstart.md#step-1-install-the-tools-once)).

If this deployment wrote to more than one schema, run the steps once for each schema this lists:

```sql
SELECT table_catalog, table_schema FROM system.information_schema.tables
WHERE table_name = 'ecg12_afib_deployment'
```

**1. Check the schema's owner** (reads only; needs `CAN_USE` on the warehouse and `SELECT` on the
table). It prints `OK` or `STOP`:

```bash
cd "$(git rev-parse --show-toplevel)/projects/ecg12-afib"
P=<profile>; T=<no_app|full>; CATALOG=<catalog>; SCHEMA=<schema>; WH=<warehouse-id>
VARS=(-t "$T" -p "$P" --var "catalog=$CATALOG" --var "schema=$SCHEMA" --var "warehouse_id=$WH")
UC="$CATALOG.$SCHEMA"
MINE="$(databricks metastores current -p "$P" -o json | jq -r .workspace_id):$(databricks bundle validate "${VARS[@]}" -o json | jq -r .workspace.root_path)"
OWNER=$(databricks api post /api/2.0/sql/statements -p "$P" --json "$(jq -n --arg wh "$WH" --arg t "$UC.ecg12_afib_deployment" \
  '{warehouse_id: $wh, wait_timeout: "50s", statement: "SELECT DISTINCT deployment_id FROM \($t)"}')" \
  | jq -r '[.result.data_array[]?[0]] | join(",")')
if [ "$OWNER" = "$MINE" ]; then echo "OK: $UC belongs to this deployment ($MINE)"
else echo "STOP: $UC belongs to '${OWNER:-no deployment}', not to this deployment ($MINE): delete nothing in it"; fi
```

On `STOP`, delete nothing in that schema (steps 3 and 4). Step 2 is still safe: it removes only
this bundle's own resources.

**2. Remove what the bundle created** (the jobs, the dashboard and (`full`) the app; the MLflow
experiment stays, see step 5). It asks you to confirm; in a script, add `--auto-approve`:

```bash
databricks bundle destroy "${VARS[@]}"
```

**3. Only after `OK`: delete this deployment's endpoints and models.** The loop deletes each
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

**4. Only after `OK`: drop the tables:** `training_data_12l`, `batch_data_12l_*`,
`arr_triaged_12l_*`, `arr_triage_history_12l`, `dailyOrweekly_arr_afib_inference_12l`,
`bio_ecg12_*_payload`, then `ecg12_afib_deployment` last.

- If the schema holds nothing else, drop it whole instead: `databricks schemas delete "$UC" --force -p "$P"`
  (a SQL `DROP SCHEMA ... CASCADE` does not work on every warehouse type).
- Finally, a workspace admin removes the app's address under Settings > Security > Embed dashboards
  ([Manage dashboard and Genie Agent embedding](https://docs.databricks.com/aws/en/ai-bi/admin/embed)).
  Skip this if you'll deploy an app with the same name again: its address stays the same.

**5. Optional: delete the MLflow experiment,** only if no other deployment of yours logs to it (by
default they share one) and you no longer need the run history:

```bash
EXP=$(databricks bundle validate "${VARS[@]}" -o json | jq -r .variables.mlflow_experiment.value)
databricks experiments delete-experiment "$(databricks experiments get-by-name "$EXP" -p "$P" -o json | jq -r .experiment.experiment_id)" -p "$P"
```
