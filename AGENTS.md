# Notes for coding agents

This repository holds biosignal projects for Databricks, each in `projects/<name>/` with its own
README, docs, bundle (`databricks.yml`) and tests. The demos are not for clinical use and use
synthetic data only.

- **`projects/ecg12-afib/`:** to deploy, check, adapt or remove it, use the skill in
  [`.agents/skills/ecg12-afib/SKILL.md`](.agents/skills/ecg12-afib/SKILL.md). It points to the
  project's docs, which are the source of truth, and lists the rules to follow: ask which CLI
  profile, catalog and warehouse to use; show `bundle validate` and `bundle plan` for the chosen
  target before deploying (for `full`, after `app/build_from_lockfiles.sh`, and with its own
  settings file in `.databricks/bundle/full/`: the `no_app` one does not apply to it); run one copy
  of the demo per person at a time; ask before anything that creates, changes or removes resources.
  `deploy.sh` stops when its plan deletes or replaces something, or moves the jobs to another schema
  or endpoint prefix: pass `--yes` only after the user has seen that plan and approved it, never on
  your own.
- **Changing code:** run the project's tests before you redeploy
  (`projects/ecg12-afib/dev/tests/run_tests_python311.sh`), and keep `projects/ecg12-afib/common/`
  and the app's copy in `projects/ecg12-afib/app/src/ecg_demo_react/backend/common/` the same (a
  test checks they match).
- **Changing the skill:** edit `.agents/skills/ecg12-afib/SKILL.md`, then copy it over
  `.claude/skills/ecg12-afib/SKILL.md`; a test checks the two are the same.
- **Never commit** credentials, workspace hostnames or IDs, customer names, or real patient data.
