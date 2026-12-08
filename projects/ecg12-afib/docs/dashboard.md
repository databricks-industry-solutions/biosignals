# Dashboard

[← ecg12-afib README](../README.md)

`resources/ecg12_afib.dashboard.yml` deploys `dashboards/ecg12_afib.lvdash.json` with both targets,
pointed at your catalog and schema and run on your `warehouse_id`. Deploying publishes it, with
`embed_credentials` from the bundle variable of that name.

New to Databricks dashboards? [Dashboards](https://docs.databricks.com/aws/en/dashboards/),
[Dashboard tutorials](https://docs.databricks.com/aws/en/dashboards/tutorials/), and dashboards in a
bundle: [Bundle resources](https://docs.databricks.com/aws/en/dev-tools/bundles/resources).

**Whose credentials the dashboard uses.**

- With `embed_credentials: true` (the default; Databricks calls it *shared data permissions*) the
  published dashboard runs every viewer's queries with the credentials of whoever published it last. Viewers (and the app's embed) need only
  `CAN_READ` on the dashboard, which the bundle grants to `viewer_group`, and see whatever the
  publisher can see: acceptable here only because every row is synthetic. So publish with the
  profile that deployed the bundle (check which identity a profile uses with
  `databricks current-user me -p <profile>`).
- **If you adapt the project to real data, set `embed_credentials` to `false`**
  (`--var embed_credentials=false`, or `--embed-credentials false` with `deploy.sh`; Databricks calls
  it *individual data permissions*). Each viewer's queries then read the data with their own
  permissions, so grant the viewers `USE CATALOG` on the catalog and `USE SCHEMA` and `SELECT` on the
  schema (or on the dashboard's tables). The SQL warehouse still runs on the publisher's
  credentials. Consider narrowing `viewer_group` from `users` too.
- Databricks docs: [Share a dashboard](https://docs.databricks.com/aws/en/dashboards/share/share)
  (shared and individual data permissions, publishing with a service principal),
  [Unity Catalog privileges reference](https://docs.databricks.com/aws/en/data-governance/unity-catalog/access-control/privileges-reference).

The dashboard has two sections:

- **Batch monitoring** reads `arr_triage_history_12l` and `dailyOrweekly_arr_afib_inference_12l`:
  the funnel (landed → flagged → AFib-positive, where AFib is atrial fibrillation), arrivals per
  hour, triage by rhythm, the AFib-probability distribution, AFib by age band and the worklist, all
  for the **latest `batch_date`**, plus the daily trend over every date.
- **Live serving** reads the two payload tables: requests, model execution time (not end-to-end
  latency) and payloads not logged per endpoint, the returned probabilities, the latest requests.
  The app's warm-up pings are counted on their own ("App warm-up pings").

**Until there is data, tiles show errors, not empty charts.** The batch tiles fail until the DAILY
job has run once. The live tiles fail with `UNRESOLVED_COLUMN` until AI Gateway (legacy) has delivered the
first request logs, 20 to 60 minutes after a request in our tests ([Live path](architecture.md#live-path)).
Then refresh the dashboard; nothing needs to be rebuilt or redeployed.

**Ask Genie needs a publish after the first DAILY run.** A published dashboard includes a Genie
Agent, which answers questions in plain language (**Ask Genie**;
[Genie Agents with dashboards](https://docs.databricks.com/aws/en/dashboards/genie-spaces)).
`bundle deploy` publishes it before DAILY has created its tables, and Ask Genie then says "Genie is
unavailable due to incompatible SQL expressions in the dashboard"; publishing again after DAILY has
run fixes it. `./deploy.sh --run-daily` does this. Otherwise run DAILY, then:

```bash
databricks bundle summary -t <target> -p <profile> --var catalog=<catalog> --var warehouse_id=<warehouse-id> -o json | jq -r '.resources.dashboards.ecg12_afib_dashboard.id'
databricks lakeview publish <dashboard-id> --json '{"embed_credentials": true, "warehouse_id": "<warehouse-id>"}' -p <profile>
```

- `<target>` is `no_app` or `full`. The first command prints `<dashboard-id>` (without `jq`, drop
  `-o json | jq ...`: the id is the part of the dashboard's web address (URL) after `/dashboardsv3/`).
- Write `"embed_credentials": false` if you deploy with it set to `false`, and keep the field either
  way: a missing one means `true` ([publish API](https://docs.databricks.com/api/workspace/lakeview/publish)).
- Or click **Publish** on the dashboard in the workspace, as the same person.

**To change the dashboard,** edit `dashboards/build_ecg_demo_dashboard.py`, run
`python dashboards/build_ecg_demo_dashboard.py` and commit the regenerated JSON (`--check` reports
whether the committed file is current). After an edit in the workspace user interface (UI), the next `bundle deploy`
of that deployment stops with "This dashboard has been modified remotely since the last bundle
deployment." unless run with `--force`, which replaces the UI edits with the file;
`databricks bundle generate dashboard --resource ecg12_afib_dashboard --force` pulls the UI version
back into the file.

**In the app** (`full` target), the Batch tab embeds the dashboard and the header's "Lakeflow" link
opens the DAILY job; the bundle passes both ids to the app, so no rebuild is needed. Embedding also
needs the app's domain on the dashboard-embedding allowlist (a workspace admin setting; `deploy.sh`
adds it; [Manage dashboard and Genie Agent embedding](https://docs.databricks.com/aws/en/ai-bi/admin/embed), [Embed a dashboard](https://docs.databricks.com/aws/en/dashboards/share/embedding/)).
