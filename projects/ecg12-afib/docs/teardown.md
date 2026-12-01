# Teardown

[← ecg12-afib README](../README.md)

Delete only what belongs to this deployment. The model and table names are the same in every
deployment, so first check that the schema is yours: the jobs record its owner in
`<catalog>.<schema>.ecg12_afib_deployment` ([One schema per deployment](configuration.md#one-schema-per-deployment)).

**1. Check the schema's owner** (reads only; needs `CAN_USE` on the warehouse and `SELECT` on the
table). It compares the recorded owner with this deployment's identity,
`<workspace id>:<bundle root path>`, and prints `OK` or `STOP`:

```bash
cd projects/ecg12-afib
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

On `STOP`, delete nothing in that schema (steps 3 and 4): it holds another deployment's models and
tables, or none of this demo's. Step 2 is still safe: it removes only this bundle's own resources.

**2. Remove what the bundle created:** the jobs, the dashboard and (`full`) the app. The MLflow
experiment is not one of them and stays, with its run history
([Where the MLflow runs go](configuration.md#where-the-mlflow-runs-go)).

```bash
databricks bundle destroy "${VARS[@]}"
```

**3. Only after `OK`: delete this deployment's endpoints and models.** Delete the endpoints named
by your `endpoint_prefix` (`<endpoint_prefix>_arr`, `<endpoint_prefix>_afib`), and only if each one
serves your own `<catalog>.<schema>` models: endpoint names are workspace-wide, so another
deployment's endpoint can have a similar name.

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

**4. Only after `OK`: drop the tables,** `ecg12_afib_deployment` last (`training_data_12l`,
`batch_data_12l_*`, `arr_triaged_12l_*`, `arr_triage_history_12l`,
`dailyOrweekly_arr_afib_inference_12l`, `bio_ecg12_*_payload`, then `ecg12_afib_deployment`). If
the schema holds nothing else, drop it whole instead: `databricks schemas delete "$UC" --force -p "$P"`
removes it with everything in it (a SQL `DROP SCHEMA ... CASCADE` also works, but not on every
warehouse type). Once `ecg12_afib_deployment` is gone, the next SETUP run in that schema records a
new owner. Finally, remove the app's domain from the embedding allowlist.

**5. Optional: delete the MLflow experiment,** only if no other deployment of yours logs to it (by
default your targets and schemas share one) and you no longer need the run history:

```bash
EXP=$(databricks bundle validate "${VARS[@]}" -o json | jq -r .variables.mlflow_experiment.value)
databricks experiments delete-experiment "$(databricks experiments get-by-name "$EXP" -p "$P" -o json | jq -r .experiment.experiment_id)" -p "$P"
```
