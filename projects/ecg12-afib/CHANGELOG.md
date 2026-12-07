# Changelog

Notable changes to the ECG/AFib 12-lead project. Format:
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A linked pull request has the full detail of
its release.

## [Unreleased]

Docs, an agent skill, and a check of the settings template. No change to notebooks, jobs or
models.

### Added
- **[Adapt it to your own project](docs/adapt.md)**, a new page: fork and branch, what you can change
  and where (including your own or public ECG data), where to edit and deploy from, and redeploying
  after a change.
- **Agent skill:** `AGENTS.md` and a skill in the open Agent Skills format, for coding agents such as
  Claude Code, Codex, Cursor, GitHub Copilot and Genie Code; it sends them to these docs and has them
  ask before changing anything
  ([Using a coding agent](docs/adapt.md#using-a-coding-agent)).
- **[Windows setup](docs/windows-setup.md)**, a new page: the one-time setup, Ubuntu in WSL.
- **[Teardown](docs/teardown.md)**: starting fresh without a full teardown, and finding every schema a
  deployment wrote to.
- **[Configuration](docs/configuration.md)**: what has to differ between two deployments, and which
  characters each name allows.

### Changed
- **Shorter, plainer docs**: each fact sits on one page, linked from the others; acronyms are spelled
  out; pages link to the Databricks docs.
- **Deploy and quickstart**: two paths, Path 1 (jobs and dashboard) and Path 2 (everything), both with
  the CLI. The quickstart is for macOS and Linux.
- **Diagrams**: an overview and a detailed one in [How it works](docs/architecture.md), and the model
  cycle in [Model lifecycle](docs/model-lifecycle.md).
- **Settings template**: `variable-overrides.example.json` still holds only the two required
  settings; a continuous integration (CI) check now confirms that a copy of it changes nothing but
  those two.
- **Naming**: the endpoints' request logging is called AI Gateway (legacy), as in Databricks' docs.

### Fixed
- The Other class's heart rate is 110–160 bpm ([Model lifecycle](docs/model-lifecycle.md) said 100–160).
- `cloudpickle` for the local tests is 3.1.1 ([Third-party licenses](docs/third-party-licenses.md) said
  3.0.0).
- With `embed_credentials: false`, dashboard viewers need no warehouse permission
  ([Dashboard](docs/dashboard.md) said `CAN_USE`).

## 2026-12-01 — AI Runtime 6, faster endpoint start, quickstart ([#8](https://github.com/databricks-industry-solutions/biosignals/pull/8))

### Changed
- Training runs on serverless AI Runtime environment 6; serving and DAILY on serverless environment 6.
- The endpoints start faster: they can use [express deployment](docs/express-deployment.md).
- `deploy.sh` shows its plan before it deploys, and checks its inputs first.
- New pages: [Quickstart](docs/quickstart.md), [Configuration](docs/configuration.md),
  [Teardown](docs/teardown.md) and [Express deployment](docs/express-deployment.md). The installation
  page is gone.
- The app limits `/api/generate` like its other routes.
- The default MLflow experiment moved to
  `/Users/<deployer>/mlflow_experiments/biosignals/biosignals-ecg12-afib` (see Upgrading).

### Fixed
- SETUP's serving step handles endpoint updates more reliably, and won't update an endpoint that
  serves another deployment's model.
- Ask Genie works after a first deployment.
- An endpoint tag that can't be set is a warning, not a failed SETUP.

### Security
- MLflow 3.18.0 instead of 3.13.0, and newer packages for the docs build: the old versions had known
  security advisories.

### Tested
- End to end on AWS and Azure. Not on Google Cloud.

### Upgrading
1. Run SETUP before DAILY.
2. SETUP moves each endpoint to the new `champion` version; the old one keeps serving until the new
   one is ready.
3. MLflow: a deployment on the old default experiment starts a new, empty one. To keep one history,
   set `mlflow_experiment` to the old path, or move the old experiment to the new path first.
4. To roll back: point both models' `champion` alias at their previous versions, then run
   `workflow/05_serve_endpoints` on its own.

## 2026-11-19 — hardening ([#5](https://github.com/databricks-industry-solutions/biosignals/pull/5))

Schema ownership checks, not-for-clinical-use notice, CI hardening, rate limits, dependency updates.

## 2026-11-04 — first release

The ecg12-afib project: SETUP and DAILY jobs, two serving endpoints, AI/BI dashboard, Databricks App.
