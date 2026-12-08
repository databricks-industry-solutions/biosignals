---
name: ecg12-afib
description: Deploy, check, adapt and tear down the ecg12-afib demo (synthetic 12-lead ECG triage and AFib classification on Databricks) with the Databricks CLI and bundles. Use when asked to deploy or redeploy ecg12-afib, fix a failed deploy or job run, change its settings, data, models, dashboard or app, or remove it.
---

# ecg12-afib: deploy and adapt the demo

The project lives in `projects/ecg12-afib/`. Its docs are the source of truth: read the page for the
task, then follow it. Don't copy commands from memory.

| Task | Read |
|---|---|
| First deploy, step by step | [quickstart](../../../projects/ecg12-afib/docs/quickstart.md) |
| Deploy paths, permissions, cost | [deploy](../../../projects/ecg12-afib/docs/deploy.md) |
| Settings and the settings file | [configuration](../../../projects/ecg12-afib/docs/configuration.md) |
| Change the data, models, dashboard or app | [adapt](../../../projects/ecg12-afib/docs/adapt.md) |
| Remove it, or start fresh | [teardown](../../../projects/ecg12-afib/docs/teardown.md) |
| Errors | [quickstart Step 9](../../../projects/ecg12-afib/docs/quickstart.md#step-9-if-something-goes-wrong) |

## Rules

1. **Ask which CLI profile to use.** Never pick one yourself; pass `-p <profile>` on every command.
2. **Ask for the catalog and SQL warehouse ID.** Never guess them. List the choices with
   `databricks catalogs list -p <profile>` and `databricks warehouses list -p <profile>`, and let the
   user pick. The same goes for every other setting: don't fill in values from old workspace assets.
3. **Pick the path with the user:** Path 1 (target `no_app`: jobs and dashboard) or Path 2 (target
   `full`: everything, including the app, built on the user's computer with apx 0.3.8 and uv).
4. **Show the plan before changing anything.** Path 1: run
   `databricks bundle validate --strict -t no_app` and `databricks bundle plan -t no_app`. Path 2:
   the `full` target reads only its own settings file, `.databricks/bundle/full/variable-overrides.json`
   (or the values as `--var` / `BUNDLE_VAR_<name>`), so make that file first; run
   `app/build_from_lockfiles.sh` (the `full` target needs the built `app/.build`), then the same two
   commands with `-t full`. Show the result and get the user's approval. On a first setup the plan
   must list only things to create; if it lists anything to change, recreate or delete, stop: an
   earlier copy is still there. `deploy.sh` shows its own plan and, when it deletes or replaces
   something, or moves the jobs to another schema or endpoint prefix, asks `Continue? [y/N]`
   (without a terminal, as for an agent, it stops). Pass
   `--yes` only after the user has seen that plan and approved it; never on your own. Ask before
   `bundle deploy`, `deploy.sh`, `bundle run`, `bundle destroy`, `remove-run-history.sh --delete` (it previews
   by default; show that preview first) or any delete: they create, change or remove billable resources, and
   SETUP trains on serverless GPU.
5. **Deploy each deployment from one place:** the local clone with the CLI, or a workspace Git folder
   with the bundle editor (Path 1 only), never both. The last deploy wins.
6. **One copy of the demo per person at a time.** To change its names or target, tear it down first
   (teardown page), then set it up again; changing names on a deployed copy does not make a second
   one. Different people in one workspace each use their own `schema`, `endpoint_prefix` and
   (Path 2) `app_name`. If a job stops with "belongs to another deployment", change those (or tear
   down the user's own earlier copy), not the checks.
7. **Settings go in `.databricks/bundle/<target>/variable-overrides.json`**, copied from
   `variable-overrides.example.json`. Values only: no host, token or password.
8. **`databricks apps delete` always takes the app's name.** Without one, inside the project folder,
   it removes everything the bundle deployed.
9. **No real patient data** in the repo, the settings or test files. The demo's data is synthetic;
   real ECGs belong only in a workspace approved for protected health information.
10. **Before a redeploy after code changes,** run the local tests:
    `projects/ecg12-afib/dev/tests/run_tests_python311.sh` (needs uv and Java).

## Checks the user can run

- Use the latest Databricks CLI (tested with 1.24.0; `databricks --version`):
  [install](https://docs.databricks.com/aws/en/dev-tools/cli/install) or [update](https://docs.databricks.com/aws/en/dev-tools/cli/install#update) it.
- `jq` is needed for both paths (the teardown uses it).
- Windows: Ubuntu in WSL first ([Windows setup](../../../projects/ecg12-afib/docs/windows-setup.md)).
