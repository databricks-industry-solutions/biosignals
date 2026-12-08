# Changelog

Notable changes to the ECG/AFib 12-lead project ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/)).
Each linked pull request has the details.

## [Unreleased]

### Added
- **New pages**: [Adapt it](docs/adapt.md) and [Windows setup](docs/windows-setup.md).
- **Agent skill** for coding agents ([Using a coding agent](docs/adapt.md#using-a-coding-agent)).
- **`remove-run-history.sh`**: deletes this copy's run history in a [full teardown](docs/teardown.md#full-teardown), after a preview.
- **Sharing warning**: `deploy.sh` warns while every workspace user can see the dashboard with your access ([Dashboard](docs/dashboard.md)).

### Changed
- **Docs**: shorter and plainer, two deploy paths ([Deploy](docs/deploy.md)), new diagrams ([How it works](docs/architecture.md)).
- **One run history per copy** ([Configuration](docs/configuration.md#where-the-mlflow-runs-go)).
- **One copy at a time**: to rename it, tear it down first ([Adapt](docs/adapt.md)).
- **`deploy.sh`** asks only before it deletes, replaces or moves something, and needs Databricks CLI 1.23.0 or later.
- **App**: safer browser settings; it stops calling the models if it cannot count requests ([App](app/README.md)).
- **Tests** run on every pull request.

### Fixed
- Small errors in the docs (heart rate, a package version, permissions).

### Upgrading
- The next deploy starts a new, empty run history. [Delete the old one](docs/configuration.md#where-the-mlflow-runs-go) when no copy needs it.
- In a script, add `--yes` to `deploy.sh` after reading its plan.
- Install `jq`: both deploy paths need it.

## 2026-12-01 — AI Runtime 6, faster endpoint start, quickstart ([#8](https://github.com/databricks-industry-solutions/biosignals/pull/8))

- **Runtime**: AI Runtime environment 6 for training; serverless environment 6 for serving and DAILY.
- **Faster endpoint start** with [express deployment](docs/express-deployment.md).
- **New pages**: [Quickstart](docs/quickstart.md), [Configuration](docs/configuration.md), [Teardown](docs/teardown.md).
- **`deploy.sh`** checks its inputs and shows its plan first.
- **Fixes**: safer endpoint updates, Ask Genie after a first deploy, a failed tag only warns, rate limit on `/api/generate`.
- **Security**: MLflow 3.18.0.
- **Tested** on AWS and Azure.
- **Upgrading**: run SETUP before DAILY. To roll back, point `champion` at the previous versions and run `workflow/05_serve_endpoints`.

## 2026-11-19 — hardening ([#5](https://github.com/databricks-industry-solutions/biosignals/pull/5))

Schema ownership checks, not-for-clinical-use notice, CI hardening, rate limits, dependency updates.

## 2026-11-04 — first release

The ecg12-afib project: SETUP and DAILY jobs, two serving endpoints, AI/BI dashboard, Databricks App.
