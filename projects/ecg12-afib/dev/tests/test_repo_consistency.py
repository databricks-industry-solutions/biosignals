"""Single-source-of-truth and portability checks: the app's copy of common/, the agent skill's two
copies, the bundle's variables, targets and resources, the job DAGs and compute, model / endpoint /
schema names only in config, no workspace-specific values in any committed file, and the generated
dashboard."""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tokenize
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from conftest import DEMO_ROOT, MLFLOW_SKINNY_REQUIRES, PIP_LINES, PREINSTALLED, SP_EXPERIMENT, pip_lines, pip_pins
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from common import config

APP_COPY = DEMO_ROOT / "app" / "src" / "ecg_demo_react" / "backend" / "common"
MIRRORED = ["__init__.py", "config.py", "ecg_signal_gen.py", "patient_info.py"]
APP_NAME_PATTERN = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?")   # lowercase letters, digits, hyphens
APP_NAME_MAX = 30                                                # Databricks app-name length limit
SKIP_DIRS = {"tests", ".build", "node_modules", "__dist__", ".venv", ".databricks", "__pycache__",
             ".pytest_cache", ".apx"}
TEXT_SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".json", ".ts", ".tsx", ".html", ".css", ".sh",
                 ".lock", ".txt"}


@pytest.mark.parametrize("module", MIRRORED)
def test_app_copy_of_common_is_byte_identical(module):
    assert (APP_COPY / module).read_bytes() == (DEMO_ROOT / "common" / module).read_bytes()


def test_app_copy_has_only_the_mirrored_modules():
    assert sorted(p.name for p in APP_COPY.glob("*.py")) == sorted(MIRRORED)


REPO_ROOT = DEMO_ROOT.parent.parent
SKILL = ".agents/skills/ecg12-afib/SKILL.md"
SKILL_CLAUDE_COPY = ".claude/skills/ecg12-afib/SKILL.md"
SKILL_NAME_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")   # no leading, trailing or doubled hyphen
# The files at the repo root these tests also check. The project folder can be used on its own (a
# zip, a sparse checkout, a workspace Git folder of the project only): then those checks skip.
REPO_ROOT_FILES = [REPO_ROOT / name for name in (SKILL, SKILL_CLAUDE_COPY, "AGENTS.md", ".gitignore")]
needs_repo_root = pytest.mark.skipif(
    not all(path.is_file() for path in REPO_ROOT_FILES),
    reason="the repo-root files (AGENTS.md, the agent skill, .gitignore) are not here: the project folder is used on its own")


@needs_repo_root
def test_agent_skill_copies_are_identical_and_follow_the_agent_skills_format():
    """The agent skill: .agents/skills/ecg12-afib/SKILL.md (Agent Skills format,
    https://agentskills.io/specification) and its copy for Claude Code in .claude/skills/ (a copy,
    not a symlink: how workspace Git folders handle symlinks is undocumented) are byte-identical;
    its name is its folder's and valid (1-64 lowercase letters, digits and hyphens), its description
    1-1024 characters; the root AGENTS.md links it."""
    canonical, claude_copy = REPO_ROOT / SKILL, REPO_ROOT / SKILL_CLAUDE_COPY
    assert canonical.is_file() and claude_copy.is_file() and not claude_copy.is_symlink()
    assert claude_copy.read_bytes() == canonical.read_bytes(), (
        f"{SKILL_CLAUDE_COPY} differs from {SKILL}: copy {SKILL} over {SKILL_CLAUDE_COPY}")
    frontmatter = re.match(r"---\n(.*?)^---$", canonical.read_text(), re.DOTALL | re.MULTILINE)
    assert frontmatter, f"{SKILL} must start with a --- YAML frontmatter block ---"
    meta = yaml.safe_load(frontmatter.group(1))
    assert isinstance(meta, dict), f"{SKILL}: the frontmatter must be a YAML mapping (name: ..., description: ...)"
    name, description = meta.get("name"), meta.get("description")
    assert name == canonical.parent.name == "ecg12-afib"
    assert isinstance(name, str) and len(name) <= 64 and SKILL_NAME_PATTERN.fullmatch(name), name
    assert isinstance(description, str) and description.strip() and len(description) <= 1024
    assert f"]({SKILL})" in (REPO_ROOT / "AGENTS.md").read_text()


def _bundle():
    return yaml.safe_load((DEMO_ROOT / "databricks.yml").read_text())


def _project_files():
    """Committed-style text files of the project (generated and dependency folders skipped)."""
    return [p for p in sorted(DEMO_ROOT.rglob("*"))
            if p.is_file() and (p.suffix in TEXT_SUFFIXES or p.name in {".gitignore", ".python-version"})
            and not (SKIP_DIRS - {"tests"}) & set(p.relative_to(DEMO_ROOT).parts)]


def test_dev_folder_is_never_deployed():
    """dev/ holds developer analysis scripts and these tests: excluded from bundle sync, outside
    the app's wheel (built from app/ only), and imported by nothing that ships."""
    assert (DEMO_ROOT / "dev" / "README.md").is_file()
    assert (DEMO_ROOT / "dev" / "signal_variety" / "analyze_signal_variety.py").is_file()
    assert "dev/**" in _bundle()["sync"]["exclude"]
    shipped = [DEMO_ROOT / "databricks.yml", DEMO_ROOT / "app" / "pyproject.toml"] + [
        p for folder in ("common", "workflow", "dashboards", "resources", "app/src")
        for p in (DEMO_ROOT / folder).rglob("*")
        if p.suffix in {".py", ".ts", ".tsx", ".yml"} and not SKIP_DIRS & set(p.parts)]
    assert len(shipped) > 30
    for path in shipped:
        assert "signal_variety" not in path.read_text(), path.relative_to(DEMO_ROOT)


def test_bundle_variables_have_no_workspace_defaults():
    """The catalog and warehouse are required (no default); the schema defaults to config.SCHEMA;
    the app name is the generic ecg12-demo; no target names a host or profile."""
    bundle = _bundle()
    assert bundle["bundle"]["name"] == "biosignals-ecg12-afib"
    variables = bundle["variables"]
    assert set(variables) == {"catalog", "schema", "warehouse_id", "endpoint_prefix", "mlflow_experiment",
                              "app_name", "viewer_group", "embed_credentials", "remove_after"}
    for required in ("catalog", "warehouse_id"):
        assert not {"default", "lookup"} & set(variables[required]), required
        assert variables[required]["description"].startswith("REQUIRED."), required
    assert variables["schema"]["default"] == config.SCHEMA == "biosignals"
    app_name = variables["app_name"]["default"]
    assert app_name == "ecg12-demo"
    assert APP_NAME_PATTERN.fullmatch(app_name) and len(app_name) <= APP_NAME_MAX
    assert "workspace-wide" in variables["app_name"]["description"]
    assert variables["viewer_group"]["default"] == "users"
    # The deployer's credentials for every dashboard viewer: on for this synthetic data, off for real data.
    assert variables["embed_credentials"]["default"] is True
    assert "real data" in variables["embed_credentials"]["description"]
    # One schema per deployment: the schema's description says so.
    assert "One schema per deployment" in variables["schema"]["description"]
    # Workspace-wide endpoint names: one prefix, default = config's (the app and 05_ fall back to it).
    assert variables["endpoint_prefix"]["default"] == config.ENDPOINT_PREFIX
    assert "workspace-wide" in variables["endpoint_prefix"]["description"]
    config.endpoint_names(variables["endpoint_prefix"]["default"])          # a valid prefix
    # One MLflow experiment per copy (target and schema), in a project subfolder of the deploying
    # identity's home folder, named after the bundle; no user is hardcoded. The folders need not
    # exist (a service principal may have no home folder): the notebooks create them before the
    # experiment (tracking.use_experiment, test_tracking.py). Not the old shared name, which
    # remove-run-history.sh never deletes.
    experiment = variables["mlflow_experiment"]["default"]
    assert experiment == (f"/Users/${{workspace.current_user.userName}}/mlflow_experiments/biosignals/"
                          f"{bundle['bundle']['name']}-${{bundle.target}}-${{var.schema}}")
    resolved = experiment.replace("${bundle.target}", "no_app").replace("${var.schema}", variables["schema"]["default"])
    assert resolved.replace("${workspace.current_user.userName}", "<id>") == SP_EXPERIMENT.replace(
        SP_EXPERIMENT.split("/")[2], "<id>")                       # the path the SP tests exercise
    assert resolved.rpartition("/")[2] != bundle["bundle"]["name"]
    assert "bundle destroy" in variables["mlflow_experiment"]["description"]
    for name, target in bundle["targets"].items():
        assert target["mode"] == "development", name
        assert not {"host", "profile"} & set(target.get("workspace") or {}), name
        assert "variables" not in target, name                  # no target pins a catalog or warehouse
    assert "workspace" not in bundle


OVERRIDES_TEMPLATE = DEMO_ROOT / "variable-overrides.example.json"
PLACEHOLDER = re.compile(r"<[a-z][a-z_-]*>")


def test_variable_overrides_template_holds_only_the_required_variables_as_placeholders():
    """variable-overrides.example.json (copied to .databricks/bundle/<target>/variable-overrides.json)
    holds exactly the bundle variables declared without a default, each as a <...> placeholder: a
    copy sets nothing else, so every other variable keeps following its databricks.yml default, and
    no workspace value can be committed in it. (The CLI reads the file as plain JSON, so it can carry
    no comments.)"""
    template = json.loads(OVERRIDES_TEMPLATE.read_text())
    variables = _bundle()["variables"]
    required = [name for name, variable in variables.items() if "default" not in variable]
    assert required == ["catalog", "warehouse_id"]
    assert template == {"catalog": "<catalog>", "warehouse_id": "<warehouse-id>"}
    for name in required:
        assert PLACEHOLDER.fullmatch(template[name]), name
    assert OVERRIDES_TEMPLATE in _project_files()       # the leak check below reads it too


@needs_repo_root
def test_the_settings_folder_is_never_committed():
    """The filled-in copy of the template lives in .databricks/, which the repo ignores."""
    assert ".databricks/" in (REPO_ROOT / ".gitignore").read_text().splitlines()


def test_no_app_target_needs_no_local_build_and_full_adds_the_app():
    """no_app (default): jobs + dashboard only, deployable from the workspace UI (no artifact build,
    no app). full: the app with its locally built source, artifact build and environment."""
    bundle = _bundle()
    targets = bundle["targets"]
    assert set(targets) == {"no_app", "full"}
    assert targets["no_app"].get("default") is True and "default" not in targets["full"]
    assert "artifacts" not in bundle and "apps" not in (bundle.get("resources") or {})
    assert "artifacts" not in targets["no_app"]
    assert "app/**" in targets["no_app"]["sync"]["exclude"]
    # no_app renames its dashboard (and changes nothing else) so the two deployments' dashboards differ.
    dashboard = yaml.safe_load((DEMO_ROOT / "resources" / "ecg12_afib.dashboard.yml").read_text())
    base_name = dashboard["resources"]["dashboards"]["ecg12_afib_dashboard"]["display_name"]
    assert targets["no_app"]["resources"] == {
        "dashboards": {"ecg12_afib_dashboard": {"display_name": f"{base_name} [no_app]"}}}
    assert "dashboards" not in targets["full"]["resources"]
    for path in sorted((DEMO_ROOT / "resources").glob("*.yml")):        # no included file adds an app
        assert "apps" not in (yaml.safe_load(path.read_text()).get("resources") or {}), path.name

    full = targets["full"]
    assert full["sync"]["include"] == ["app/.build"]
    assert full["artifacts"] == {"ecg12_afib_app": {"path": "./app", "build": "./build_from_lockfiles.sh"}}
    apps = full["resources"]["apps"]
    assert list(apps) == ["ecg12_afib_app"]
    app = apps["ecg12_afib_app"]
    assert app["name"] == "${var.app_name}" and app["source_code_path"] == "./app/.build"
    # The bundle's command overrides app.yml's; keep them the same.
    assert app["config"]["command"] == yaml.safe_load((DEMO_ROOT / "app" / "app.yml").read_text())["command"]
    env = {e["name"]: e["value"] for e in app["config"]["env"]}
    assert env == {"ECG_DEMO_REACT_CATALOG": "${var.catalog}", "ECG_DEMO_REACT_UC_SCHEMA": "${var.schema}",
                   "ECG_DEMO_REACT_ENDPOINT_PREFIX": "${var.endpoint_prefix}",
                   "ECG_DEMO_REACT_DASHBOARD_ID": "${resources.dashboards.ecg12_afib_dashboard.id}",
                   "ECG_DEMO_REACT_DAILY_JOB_ID": "${resources.jobs.ecg12_afib_daily.id}"}
    assert "ecg12_afib_daily" in _jobs()                                     # the job that id refers to
    assert app["permissions"] == [{"group_name": "${var.viewer_group}", "level": "CAN_USE"}]
    # Those env names are the backend's AppConfig fields (env prefix ECG_DEMO_REACT_).
    app_config = (DEMO_ROOT / "app" / "src" / "ecg_demo_react" / "backend" / "core" / "_config.py").read_text()
    for field in ("catalog: str", "uc_schema: str", "endpoint_prefix: str", "dashboard_id: str | None",
                  "daily_job_id: str | None"):
        assert f"    {field}" in app_config, field
    pyproject = (DEMO_ROOT / "app" / "pyproject.toml").read_text()
    assert 'app-slug = "ecg_demo_react"' in pyproject                        # -> prefix ECG_DEMO_REACT_


def test_dashboard_is_a_bundle_resource_on_the_bundle_variables():
    dashboards = yaml.safe_load((DEMO_ROOT / "resources" / "ecg12_afib.dashboard.yml").read_text())["resources"]["dashboards"]
    assert list(dashboards) == ["ecg12_afib_dashboard"]
    dash = dashboards["ecg12_afib_dashboard"]
    assert (DEMO_ROOT / "resources" / dash["file_path"]).resolve() == DEMO_ROOT / "dashboards" / "ecg12_afib.lvdash.json"
    assert (dash["warehouse_id"], dash["dataset_catalog"], dash["dataset_schema"]) == (
        "${var.warehouse_id}", "${var.catalog}", "${var.schema}")
    assert dash["embed_credentials"] == "${var.embed_credentials}" and "parent_path" not in dash
    assert dash["permissions"] == [{"group_name": "${var.viewer_group}", "level": "CAN_READ"}]


def test_app_bounds_every_endpoint_call_and_tags_its_warmup_pings():
    """Read, not run (this environment has no FastAPI; test_app_backend.py runs the routes in the
    app's own): one serving client bounded by SERVING_TIMEOUT_S for every live call, /api/warmup
    tagged with WARMUP_REQUEST_ID, the UI's limit on Triage -> Classify built on the backend's bound
    (2 x (30 + 10) = 80 s), and its not-for-clinical-use notices."""
    assert (config.SERVING_TIMEOUT_S, config.WARMUP_INTERVAL_S, config.WARMUP_REQUEST_ID) == (30, 600, "app-warmup")
    assert config.WARMUP_INTERVAL_S < 30 * 60                     # inside the endpoints' 30 min idle window
    backend = DEMO_ROOT / "app" / "src" / "ecg_demo_react" / "backend"
    router = (backend / "router.py").read_text()
    assert ("http_timeout_seconds=config.SERVING_TIMEOUT_S,\n"
            "            retry_timeout_seconds=config.SERVING_TIMEOUT_S," in router)
    assert router.count("serving.serving_endpoints.query(") == 1             # every call goes through _predict
    assert "ws.serving_endpoints" not in router
    assert '@router.post("/warmup"' in router and "client_request_id=config.WARMUP_REQUEST_ID" in router
    for status in (429, 502, 503):
        assert f"_endpoint_error({status}," in router, status
    for field in ("daily_job_id=settings.daily_job_id", "serving_timeout_s=config.SERVING_TIMEOUT_S",
                  "warmup_interval_s=config.WARMUP_INTERVAL_S", "arr_endpoint=settings.endpoints[0]",
                  "afib_endpoint=settings.endpoints[1]", "arr_endpoint, afib_endpoint = settings.endpoints",
                  "endpoints = list(settings.endpoints)"):
        assert field in router, field                                       # endpoint names: endpoint_prefix
    assert "return endpoint_names(self.endpoint_prefix)" in (backend / "core" / "_config.py").read_text()
    ui = (DEMO_ROOT / "app" / "src" / "ecg_demo_react" / "ui" / "routes" / "index.tsx").read_text()
    assert "const UI_MARGIN_S = 10;" in ui and "2 * (cfg.serving_timeout_s + UI_MARGIN_S)" in ui
    for text in ("Cancel</Button>", "Retry</Button>", "New reading", "Reading…", "Each ECG is read in and scored live",
                 "Synthetic, non-PII", 'document.addEventListener("visibilitychange"', "c.daily_job_id",
                 "<strong>Not for clinical use.</strong>", "{analysis.notice}", "retryAfterS(err)",
                 "<Ext href={SOURCE_REPO_URL}", 'title="Source code on GitHub"'):
        assert text in ui, text
    assert ui.count("const SOURCE_REPO_URL =") == 1                         # one constant, not app config
    assert re.search(r'ECG/AFib<sup aria-hidden="true"[^>]*>↗</sup>', ui)   # screen readers skip the arrow
    api = (DEMO_ROOT / "app" / "src" / "ecg_demo_react" / "ui" / "lib" / "api.ts").read_text()
    for generated in ("export const warmup = async", "daily_job_id: string | null;", "serving_timeout_s: number;",
                      "export interface ServingError {", "export interface RateLimited {", "export interface Unavailable {", "notice?: string;"):
        assert generated in api, generated                                 # the TS client was regenerated


def test_deploy_script_is_valid_bash_and_reads_endpoint_names_from_config():
    script = (DEMO_ROOT / "deploy.sh").read_text()
    subprocess.run(["bash", "-n", str(DEMO_ROOT / "deploy.sh")], check=True)
    assert script.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in script
    assert "config.endpoint_names(sys.argv[1])" in script and '"$ENDPOINT_PREFIX"' in script
    assert '--var "endpoint_prefix=$ENDPOINT_PREFIX"' in script
    assert not set(config.endpoint_names()) & set(re.findall(r"\w+", script))   # (the help text shows the default prefix)
    # --skip-embed-allowlist makes no settings call: the skip branch comes before the first one.
    step9 = script[script.index('step "9/9'):]
    assert step9.index("SKIP_ALLOWLIST -eq 1") < step9.index("databricks settings")
    # Step 1 reads the embedding settings (unless skipped), so a caller who cannot stops before
    # anything is built or deployed; step 9 writes back with the etag it read (optimistic concurrency).
    step1 = script[:script.index('step "2/9')]
    assert step1.index("SKIP_ALLOWLIST -eq 0") < step1.index("aibi-dashboard-embedding-access-policy get")
    assert step1.index("SKIP_ALLOWLIST -eq 0") < step1.index("read_approved_domains >/dev/null")
    assert "--arg etag" in step9 and "{etag: $etag}" in step9 and "attempt" in step9
    assert '--var "embed_credentials=$EMBED_CREDENTIALS"' in script
    assert '--var "mlflow_experiment=$MLFLOW_EXPERIMENT"' in script
    for step in ("bundle validate --strict", "bundle plan", "bundle deploy", "bundle run ecg12_afib_setup",
                 "serving-endpoints update-permissions", "CAN_QUERY", "bundle run ecg12_afib_app",
                 "aibi-dashboard-embedding-approved-domains"):
        assert step in script, step
    # One check of the values (check_values, the notebooks' own checks from common/config.py),
    # defined once and run twice with the same list: on the flags before step 1 (before any command,
    # so before the app build), and in step 3 on the values the bundle resolved, after validate and
    # before the plan, all bundle commands with the same arguments and before the deploy. A failed
    # validate or plan prints its hint, then the step's ERR summary.
    values = ('"catalog=$CATALOG" "schema=$SCHEMA" "warehouse_id=$WAREHOUSE_ID" "endpoint_prefix=$ENDPOINT_PREFIX" \\\n'
              '  "mlflow_experiment=$MLFLOW_EXPERIMENT" "embed_credentials=$EMBED_CREDENTIALS" "remove_after=$REMOVE_AFTER"')
    before_step1 = script[:script.index('step "1/9')]
    assert script.count("check_values() {") == 1 and script.count("check_values ") == 2
    assert f"check_values --flags {values} || exit 2" in before_step1
    for check in ("config.check_identifier(value, name)", "config.endpoint_names(value)",
                  "config.resolve_mlflow_experiment(value)"):
        assert script.count(check) == 1 and check in before_step1, check
    step3 = script[script.index('step "3/9'):script.index('step "4/9')]
    validate = step3.index('resolved=$(databricks bundle validate --strict -o json "${BUNDLE[@]}")')
    reads = [step3.index(f"{name}=$(resolved_var {var})") for name, var in RESOLVED_VARS.items()]
    check = step3.index(f"check_values {values} || exit 1")
    lookup = step3.index("print(*config.endpoint_names(sys.argv[1]))")
    plan = step3.index('databricks bundle plan -o json "${BUNDLE[@]}"')
    assert validate < min(reads) and max(reads) < check < lookup < plan
    assert step3.index("|| hint", plan) < step3.index(PLAN_HINT, plan)
    assert "hint() { echo \"ERROR: $*\" >&2; return 1; }" in step3         # no exit: the ERR trap reports the step
    assert script.index('step "4/9') < script.index('apps get "$APP_NAME"')


# The values deploy.sh reads back from `bundle validate -o json` (shell variable -> bundle variable).
RESOLVED_VARS = {"CATALOG": "catalog", "SCHEMA": "schema", "WAREHOUSE_ID": "warehouse_id", "ENDPOINT_PREFIX": "endpoint_prefix",
                 "MLFLOW_EXPERIMENT": "mlflow_experiment", "APP_NAME": "app_name",
                 "EMBED_CREDENTIALS": "embed_credentials", "VIEWER_GROUP": "viewer_group", "REMOVE_AFTER": "remove_after"}
# Printed by deploy.sh when `databricks bundle plan` fails (for example "lineage mismatch in state
# files": the folder's deployment state belongs to another workspace).
PLAN_HINT = ("If you deployed this folder to another workspace before, use a fresh clone or delete "
             ".databricks/bundle/full/")
# Printed by deploy.sh in step 3 when the resolved values are the defaults embed_credentials true
# and viewer_group users.
SHARED_DASHBOARD_WARNING = "WARNING: every workspace user can see the dashboard, with your access"
# A stand-in for the Databricks CLI, so deploy.sh runs end to end without a workspace. It logs every
# call, reports version FAKE_CLI_VERSION (default 1.24.0), and resolves the bundle variables as
# the CLI does: --var, then BUNDLE_VAR_<name>, then the variable-overrides file (FAKE_OVERRIDES, the
# file's JSON), then databricks.yml's defaults (FAKE_DEFAULTS), with the references in them
# (${workspace.current_user.userName}, ${bundle.target}, ${var.schema}) filled in; `bundle validate`
# fails on a required variable with no value, and writes FAKE_VALIDATE_WARNING to stderr when set. `bundle plan`
# fails when PLAN_FAILS=1, and with -o json answers the CLI's plan JSON for FAKE_PLAN (resource key ->
# plan entry, e.g. {"jobs.ecg12_afib_setup": {"action": "update"}}; default: one unchanged job), or
# with the whole reply FAKE_PLAN_REPLY when that is set; `apps get` /
# `serving-endpoints get` answer for any name; `bundle summary` names the deployed dashboard
# FAKE_DASHBOARD_ID (none when it is empty) and fails when SUMMARY_FAILS=1, or, as the CLI's own
# check does (bundle/config/mutator/initialize_urls.go in github.com/databricks/cli), when the
# profile's workspace_id line (FAKE_PROFILE_WORKSPACE_ID; no line when unset) is not the id of the
# workspace its host connects to (FAKE_WORKSPACE_ID); `lakeview publish` fails when PUBLISH_FAILS=1;
# `apps get` names the service principal FAKE_APP_SP (default sp-1).
# For remove-run-history.sh: `bundle summary` also names the deployed SETUP job FAKE_SETUP_JOB_ID
# (default 123; none when empty); `jobs get` answers that job with the mlflow_experiment parameter
# FAKE_EXPERIMENT and the deployment_id parameter "{{workspace.id}}:<OWN_ROOT>", or fails as the CLI
# does for a deleted job (FAKE_JOB_GONE=1); `experiments search-experiments` finds the experiment
# stored as FAKE_STORED_NAME (default FAKE_EXPERIMENT), only when the filter names it exactly, as
# experiment FAKE_EXPERIMENT_ID (nothing when that is empty); `experiments search-runs` returns one
# run per entry of FAKE_RUN_JOBS (a JSON list: the job id in the run's mlflow.databricks.jobID tag,
# null for a run without the tag, or {"job": ..., "deployment": ...} for a run that also has the
# deployment tag ecg12_afib.deployment_id); `workspace list`
# lists FAKE_FOLDER_ITEMS items (default 0: an empty folder). FAIL_ON names one "<command>
# <subcommand>" that fails with PERMISSION_DENIED.
# The app build stand-in logs "app build" to the same log.
STUB_DATABRICKS = r"""#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["DATABRICKS_LOG"], "a") as log:
    log.write(" ".join(args) + "\n")
def out(value):
    print(json.dumps(value))
if " ".join(args[:2]) == os.environ.get("FAIL_ON"):
    sys.exit(f"Error: PERMISSION_DENIED: you cannot {' '.join(args[:2])}")
if args == ["--version"]:
    print(f"Databricks CLI v{os.environ.get('FAKE_CLI_VERSION', '1.24.0')}")
elif args[:2] == ["current-user", "me"]:
    out({"userName": "someone@example.org"})
elif args[:2] == ["bundle", "validate"]:
    if os.environ.get("FAKE_VALIDATE_WARNING"):
        print(os.environ["FAKE_VALIDATE_WARNING"], file=sys.stderr)
    values = {k: v for k, v in json.loads(os.environ["FAKE_DEFAULTS"]).items() if v is not None}
    values.update(json.loads(os.environ.get("FAKE_OVERRIDES") or "{}"))
    values.update({k[len("BUNDLE_VAR_"):]: v for k, v in os.environ.items() if k.startswith("BUNDLE_VAR_")})
    values.update(dict(a.split("=", 1) for a, flag in zip(args[1:], args) if flag == "--var"))
    for name in json.loads(os.environ["FAKE_DEFAULTS"]):
        if name not in values:
            sys.exit(f"Error: no value assigned to required variable {name}.")
    target = args[args.index("-t") + 1] if "-t" in args else "no_app"
    values = {k: v.replace("${workspace.current_user.userName}", "someone@example.org").replace("${bundle.target}", target)
              if isinstance(v, str) else v for k, v in values.items()}
    values = {k: v.replace("${var.schema}", values["schema"]) if isinstance(v, str) else v for k, v in values.items()}
    out({"variables": {k: {"value": v} for k, v in values.items()}}) if "json" in args else print("Validation OK!")
elif args[:2] == ["bundle", "plan"]:
    if os.environ.get("PLAN_FAILS") == "1":
        sys.exit("Error: lineage mismatch in state files")
    entries = json.loads(os.environ.get("FAKE_PLAN") or '{"jobs.ecg12_afib_setup": {"action": "skip"}}')
    if "FAKE_PLAN_REPLY" in os.environ:         # the whole reply, as given
        print(os.environ["FAKE_PLAN_REPLY"])
    elif "json" in args:
        out({"plan_version": 2, "plan": {f"resources.{key}": entry for key, entry in entries.items()}})
    else:
        print("Plan: 0 to add, 0 to change, 0 to delete, 1 unchanged")
elif args[:2] in (["bundle", "deploy"], ["bundle", "run"]) or args[:2] == ["serving-endpoints", "update-permissions"]:
    pass
elif args[:2] == ["bundle", "summary"]:
    configured, connected = os.environ.get("FAKE_PROFILE_WORKSPACE_ID", ""), os.environ.get("FAKE_WORKSPACE_ID", "1111")
    if configured and configured != connected:
        sys.exit(f"Error: workspace_id {configured} in your configuration does not match the connected workspace "
                 f"(ID: {connected}); remove or correct workspace_id in your profile or bundle config to disambiguate")
    if os.environ.get("SUMMARY_FAILS") == "1":
        sys.exit("Error: failed to load the deployment state")
    dashboard_id = os.environ.get("FAKE_DASHBOARD_ID", "dash-1")
    job_id = os.environ.get("FAKE_SETUP_JOB_ID", "123")
    out({"resources": {"dashboards": {"ecg12_afib_dashboard": {"id": dashboard_id} if dashboard_id else {}},
                       "jobs": {"ecg12_afib_setup": {"id": job_id} if job_id else {}}}})
elif args[:2] == ["jobs", "get"]:
    if os.environ.get("FAKE_JOB_GONE") == "1":
        sys.exit(f"Error: Job {args[2]} does not exist.")
    out({"job_id": int(args[2]), "settings": {"parameters": [
        {"name": "catalog_name", "default": "cat"}, {"name": "schema_name", "default": "biosignals"},
        {"name": "mlflow_experiment", "default": os.environ["FAKE_EXPERIMENT"]},
        {"name": "deployment_id", "default": "{{workspace.id}}:/Workspace/Users/someone@example.org/.bundle/biosignals-ecg12-afib/no_app"}]}})
elif args[:2] == ["experiments", "search-experiments"]:
    found = os.environ.get("FAKE_EXPERIMENT_ID", "")
    stored = os.environ.get("FAKE_STORED_NAME") or os.environ["FAKE_EXPERIMENT"]
    asked = args[args.index("--filter") + 1]
    out([{"experiment_id": found, "name": stored, "lifecycle_stage": "active"}]
        if found and asked == f"name = '{stored}'" else [])
elif args[:2] == ["experiments", "search-runs"]:
    def tags(run):
        job, deployment = (run.get("job"), run.get("deployment")) if isinstance(run, dict) else (run, None)
        return ([{"key": "mlflow.source.type", "value": "JOB"}]
                + ([{"key": "mlflow.databricks.jobID", "value": job}] if job else [])
                + ([{"key": "ecg12_afib.deployment_id", "value": deployment}] if deployment else []))
    out([{"info": {"run_id": f"run-{i}"}, "data": {"tags": tags(run)}}
         for i, run in enumerate(json.loads(os.environ.get("FAKE_RUN_JOBS", "[]")))])
elif args[:2] in (["experiments", "delete-experiment"], ["workspace", "delete"]):
    pass
elif args[:2] == ["workspace", "list"]:
    out([{"path": f"{args[2]}/item-{i}", "object_type": "MLFLOW_EXPERIMENT"} for i in range(int(os.environ.get("FAKE_FOLDER_ITEMS", "0")))])
elif args[:2] == ["lakeview", "publish"]:
    if os.environ.get("PUBLISH_FAILS") == "1":
        sys.exit("Error: PERMISSION_DENIED: cannot publish")
    out({"display_name": "dashboard"})
elif args[:2] == ["apps", "get"]:
    out({"service_principal_client_id": os.environ.get("FAKE_APP_SP", "sp-1"), "url": f"https://{args[2]}.example.org"})
elif args[:2] == ["serving-endpoints", "get"]:
    out({"id": f"id-{args[2]}"})
else:
    sys.exit(f"stand-in: unexpected call: {' '.join(args)}")
"""
STUB_APX = '#!/usr/bin/env bash\n[[ "$1" == bun ]] && echo 1.0.0 || echo "apx 0.3.8"\n'
STUB_UV = '#!/usr/bin/env bash\necho "uv 0.0.0"\n'


def _run_deploy_script(tmp_path, *flags, overrides=None, plan_fails=False, env=None, stdin=subprocess.DEVNULL):
    """deploy.sh on a copy of itself and common/, with stand-ins for the CLI, apx, uv and the app
    build; --skip-embed-allowlist, so it makes no settings call. `env` adds environment variables
    (BUNDLE_VAR_<name>, FAKE_VALIDATE_WARNING, FAKE_PLAN). Its input is not a terminal unless `stdin`
    is one. Returns (result, CLI calls and "app build"))."""
    root, bin_dir = tmp_path / "project", tmp_path / "bin"
    shutil.copytree(DEMO_ROOT / "common", root / "common", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(DEMO_ROOT / "deploy.sh", root / "deploy.sh")
    for path, text in ((bin_dir / "databricks", STUB_DATABRICKS), (bin_dir / "apx", STUB_APX),
                       (bin_dir / "uv", STUB_UV), (root / "app" / "build_from_lockfiles.sh", '#!/usr/bin/env bash\necho "app build" >>"$DATABRICKS_LOG"\n')):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    log = tmp_path / "databricks.log"
    log.write_text("")
    defaults = {name: variable.get("default") for name, variable in _bundle()["variables"].items()}
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin:{Path(shutil.which('jq')).parent}:{Path(sys.executable).parent}",
           "HOME": str(tmp_path), "DATABRICKS_LOG": str(log), "PLAN_FAILS": "1" if plan_fails else "0",
           "FAKE_DEFAULTS": json.dumps(defaults), "FAKE_OVERRIDES": json.dumps(overrides or {}), **(env or {})}
    result = subprocess.run(["bash", str(root / "deploy.sh"), "-p", "prof", "--skip-embed-allowlist", *flags],
                            capture_output=True, text=True, env=env, timeout=60, check=False, stdin=stdin)
    return result, log.read_text().splitlines()


def test_deploy_script_help_shows_the_default_experiment_path_on_one_line():
    """--help prints the default experiment path whole, so it can be copied; databricks.yml's default
    is the same path."""
    result = subprocess.run(["bash", str(DEMO_ROOT / "deploy.sh"), "--help"], capture_output=True, text=True,
                            timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    path = "/Users/<you>/mlflow_experiments/biosignals/biosignals-ecg12-afib-full-<schema>"
    assert any(line.strip() == path for line in result.stdout.splitlines()), result.stdout
    assert _bundle()["variables"]["mlflow_experiment"]["default"] == path.replace(
        "<you>", "${workspace.current_user.userName}").replace("full-<schema>", "${bundle.target}-${var.schema}")


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("version, ok", [("0.286.0", False), ("1.22.9", False), ("1.23.0", True), ("1.24.0", True)])
def test_deploy_script_needs_the_cli_version_of_every_command_it_runs(tmp_path, version, ok):
    """deploy.sh needs CLI 1.23.0 or later (older ones stop with "... does not support:
    deployment_history_shadow" on a folder the workspace's bundle editor deployed); an older one
    stops the script in step 1, before the app build."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", env={"FAKE_CLI_VERSION": version})
    if ok:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1 and f"need Databricks CLI 1.23.0 or later (use the latest), found {version}" in result.stderr, result.stderr
        assert "app build" not in calls and "==> 2/9" not in result.stdout


# Plans for the stop point in step 3 (resource key -> the CLI's plan entry).
FIRST_SETUP_PLAN = {"jobs.ecg12_afib_setup": {"action": "create"}, "apps.ecg12_afib_app": {"action": "create"}}
def _job_update(schema="biosignals", prefix="bio_ecg12", action="update"):
    """A job entry of the plan as the CLI writes it: the job's deployed parameters in remote_state
    (no endpoint_prefix when ``prefix`` is None, as in the DAILY job)."""
    return {"action": action, "remote_state": {"parameters": [
        {"name": "catalog_name", "default": "cat"}, {"name": "schema_name", "default": schema},
        *([{"name": "endpoint_prefix", "default": prefix}] if prefix is not None else [])]}}


# Redeploys that go on without asking: the same schema and endpoint prefix as the settings (the
# defaults here), whatever else changes.
SAME_SETTINGS_PLANS = {
    "update": {"jobs.ecg12_afib_setup": _job_update(), "apps.ecg12_afib_app": {"action": "skip"}},
    "update_id": {"dashboards.ecg12_afib_dashboard": {"action": "update_id"}},
    "resize": {"jobs.ecg12_afib_setup": _job_update(action="resize")},
    "app-only": {"apps.ecg12_afib_app": {"action": "update"}},
    "daily-has-no-prefix": {"jobs.ecg12_afib_daily": _job_update(prefix=None)},
}
# Redeploys that ask first (stop without a terminal), and what the script says.
REDEPLOY_PLANS = {
    "recreate": ({"apps.ecg12_afib_app": {"action": "recreate"}, "jobs.ecg12_afib_setup": {"action": "create"}},
                 "deletes or replaces something already deployed: recreate apps.ecg12_afib_app."),
    "delete": ({"jobs.ecg12_afib_daily": {"action": "delete"}},
               "deletes or replaces something already deployed: delete jobs.ecg12_afib_daily."),
    "other-schema": ({"jobs.ecg12_afib_setup": _job_update(schema="team_a")},
                     "(jobs.ecg12_afib_setup: schema team_a -> biosignals)"),
    "other-prefix": ({"jobs.ecg12_afib_setup": _job_update(prefix="team_a")},
                     "(jobs.ecg12_afib_setup: endpoint prefix team_a -> bio_ecg12)"),
    "unreadable": ({"jobs.ecg12_afib_daily": {"action": "update"}},
                   "(jobs.ecg12_afib_daily: could not read its current schema)"),
    "setup-without-prefix": ({"jobs.ecg12_afib_setup": _job_update(prefix=None)},
                             "(jobs.ecg12_afib_setup: could not read its current endpoint prefix)"),
}
STOPPED_NO_TERMINAL = "there is no terminal to ask"


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("plan", [FIRST_SETUP_PLAN, {"jobs.ecg12_afib_setup": {"action": "skip"}},
                                  {"jobs.ecg12_afib_daily": {"action": "delete", "gone": True}},
                                  {"jobs.ecg12_afib_daily": {"action": "delete", "state_only": True}},
                                  *SAME_SETTINGS_PLANS.values()],
                         ids=["first-setup", "unchanged", "gone", "state-only", *SAME_SETTINGS_PLANS])
def test_deploy_script_goes_on_without_asking_when_the_plan_changes_nothing_deployed(tmp_path, plan):
    """A plan that only creates (a first setup), changes nothing, deletes only what is already gone
    from the workspace (the CLI counts those as no change), or updates with the same schema and
    endpoint prefix as the jobs already have (a normal redeploy) deploys without asking, even with
    no terminal; the plan's lines are printed."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", env={"FAKE_PLAN": json.dumps(plan)})
    assert result.returncode == 0, result.stderr
    assert "Continue?" not in result.stderr and "--yes given" not in result.stdout
    assert [c for c in calls if c.startswith("bundle deploy")]
    if plan is FIRST_SETUP_PLAN:
        assert "  create jobs.ecg12_afib_setup\n  create apps.ecg12_afib_app\n" in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("kind", REDEPLOY_PLANS)
def test_deploy_script_stops_without_a_terminal_when_the_plan_changes_what_is_deployed(tmp_path, kind):
    """A plan that recreates or deletes something already deployed, or updates jobs deployed with
    another schema or endpoint prefix (another copy's), or whose deployed schema it cannot read
    (asked rather than guessed), with no terminal to ask (CI, an agent) and no --yes, stops before
    deploying, saying which case, naming --yes and the teardown."""
    plan, says = REDEPLOY_PLANS[kind]
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh",
                                       env={"FAKE_PLAN": json.dumps(plan)})
    assert result.returncode == 1, result.stdout
    assert STOPPED_NO_TERMINAL in result.stderr and "rerun with --yes" in result.stderr
    assert says in result.stdout and "docs/teardown.md" in result.stdout, result.stdout
    assert not [c for c in calls if c.startswith(("bundle deploy", "bundle run"))]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("position", ["first", "last"])
def test_deploy_script_goes_on_with_yes_when_the_plan_changes_what_is_deployed(tmp_path, position):
    """--yes (anywhere among the other flags) answers the question: the script says so and deploys."""
    flags = ["--catalog", "cat", "--warehouse-id", "wh", "--run-daily"]
    flags = ["--yes", *flags] if position == "first" else [*flags, "--yes"]
    result, calls = _run_deploy_script(tmp_path, *flags, env={"FAKE_PLAN": json.dumps(REDEPLOY_PLANS["recreate"][0])})
    assert result.returncode == 0, result.stderr
    assert "--yes given: going on." in result.stdout and "Continue?" not in result.stderr
    assert [c for c in calls if c.startswith("bundle deploy")] and [c for c in calls if "ecg12_afib_daily" in c]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("answer, goes_on", [("y", True), ("yes", True), ("n", False), ("", False)])
def test_deploy_script_asks_at_a_terminal_when_the_plan_changes_what_is_deployed(tmp_path, answer, goes_on):
    """At a terminal (a pseudo-terminal here), the script asks "Continue? [y/N]": y or yes deploys,
    anything else (Enter included) stops with nothing changed."""
    import pty

    controller, terminal = pty.openpty()
    try:
        os.write(controller, f"{answer}\n".encode())
        result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh",
                                           env={"FAKE_PLAN": json.dumps(REDEPLOY_PLANS["other-schema"][0])}, stdin=terminal)
    finally:
        os.close(terminal)
        os.close(controller)
    deployed = [c for c in calls if c.startswith("bundle deploy")]
    if goes_on:
        assert result.returncode == 0 and deployed, result.stderr
    else:
        assert result.returncode == 1 and not deployed
        assert "stopped before deploying: nothing was changed." in result.stderr
    assert STOPPED_NO_TERMINAL not in result.stderr


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("reply", ['"not a plan"', "[]", "{}", '{"something": 1}', '{"plan": []}',
                                   '{"plan": null, "plan_version": 2}', "not json"])
def test_deploy_script_stops_on_a_plan_reply_it_cannot_read(tmp_path, reply):
    """A reply that is not the plan JSON (not an object, no plan and no plan_version, a plan that is
    not an object) stops step 3 with the reply, before deploying, instead of passing as empty."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", env={"FAKE_PLAN_REPLY": reply})
    assert result.returncode == 1, result.stdout
    assert "unexpected reply from databricks bundle plan -o json (not a plan)" in result.stderr, result.stderr
    assert not [c for c in calls if c.startswith("bundle deploy")]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_goes_on_with_an_empty_plan(tmp_path):
    """The CLI leaves out an empty plan map ("plan" is omitzero) but keeps plan_version: that is a
    plan with nothing to do, and the script goes on."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh",
                                       env={"FAKE_PLAN_REPLY": '{"plan_version": 2, "cli_version": "1.24.0"}'})
    assert result.returncode == 0, result.stderr
    assert "nothing to create, change or delete" in result.stdout and [c for c in calls if c.startswith("bundle deploy")]


# Printed by deploy.sh in step 1 when the profile's workspace_id is not the connected workspace's.
WORKSPACE_ID_HINT = "its workspace_id does not match the workspace its host connects to"
# Step 1's workspace_id check: `bundle summary` on an empty bundle in a temporary folder.
WORKSPACE_ID_CHECK = "bundle summary -p prof -o json"


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_stops_in_step_1_on_a_workspace_id_of_another_workspace(tmp_path):
    """A profile whose workspace_id line names another workspace than its host connects to works for
    every command but `bundle summary` (step 6). deploy.sh runs that check in step 1 and stops with
    what to change in the profile, before the app is built or anything is validated or deployed."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", "--run-daily",
                                       env={"FAKE_PROFILE_WORKSPACE_ID": "1234567890", "FAKE_WORKSPACE_ID": "1111"})
    assert result.returncode == 1, result.stderr
    assert "workspace_id 1234567890 in your configuration does not match the connected workspace (ID: 1111)" in result.stderr
    assert f"profile 'prof': {WORKSPACE_ID_HINT}" in result.stderr and "from [prof] in ~/.databrickscfg" in result.stderr
    assert "==> 1/9" in result.stdout and "==> 2/9" not in result.stdout
    assert calls[-1] == WORKSPACE_ID_CHECK and "app build" not in calls
    assert not [c for c in calls if c.startswith(("bundle validate", "bundle deploy", "bundle run"))]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("env", [{"FAKE_PROFILE_WORKSPACE_ID": "1111", "FAKE_WORKSPACE_ID": "1111"}, {"FAKE_WORKSPACE_ID": "1111"}],
                         ids=["matching-workspace-id", "no-workspace-id-line"])
def test_deploy_script_goes_on_with_a_workspace_id_that_matches_or_is_absent(tmp_path, env):
    """A workspace_id that is the connected workspace's, or none in the profile: step 1's check
    passes before the app build, and the install runs to the end, republish included."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", "--run-daily",
                                       env={**env, "FAKE_DASHBOARD_ID": "dash-9"})
    assert result.returncode == 0, result.stderr
    assert calls.index(WORKSPACE_ID_CHECK) < calls.index("app build") < calls.index(
        "bundle validate --strict -o json -t full -p prof --var catalog=cat --var warehouse_id=wh")
    # No warning but the one the defaults always get (embed_credentials true, viewer_group users).
    other = result.stderr.replace(SHARED_DASHBOARD_WARNING, "")
    assert WORKSPACE_ID_HINT not in result.stderr and "WARNING" not in other
    assert "republished dashboard dash-9" in result.stdout and "Done. App: " in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_only_warns_when_the_workspace_id_check_fails_otherwise(tmp_path):
    """Step 1's check failing for another reason does not stop the script (step 6, the one step that
    needs it, only warns too): a warning with the CLI's message, then the install goes on."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", env={"SUMMARY_FAILS": "1"})
    assert result.returncode == 0, result.stderr
    assert "WARNING: could not check the profile's workspace_id" in result.stderr
    assert "failed to load the deployment state" in result.stderr and WORKSPACE_ID_HINT not in result.stderr
    assert calls.index(WORKSPACE_ID_CHECK) < calls.index("app build") and "Done. App: " in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("plan_fails", [True, False])
def test_deploy_script_stops_on_a_failed_plan(tmp_path, plan_fails):
    """deploy.sh runs `bundle plan` with the validate / deploy arguments right after validate: a failed
    plan prints the hint, then the step's usual "failed during" summary, and never deploys; a plan
    that passes goes on to the deploy and the rest of the install."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", plan_fails=plan_fails)
    args = "-t full -p prof --var catalog=cat --var warehouse_id=wh"
    assert calls.index(f"bundle validate --strict -o json {args}") + 1 == calls.index(f"bundle plan -o json {args}"), result.stderr
    if plan_fails:
        assert result.returncode == 1
        assert "lineage mismatch in state files" in result.stderr
        assert "ERROR: databricks bundle plan failed" in result.stderr and PLAN_HINT in result.stderr
        assert "ERROR: deploy.sh failed during: 3/9 bundle validate and plan" in result.stderr
        assert result.stderr.index(PLAN_HINT) < result.stderr.index("deploy.sh failed during")
        assert not [c for c in calls if c.startswith("bundle deploy")]
    else:
        assert result.returncode == 0, result.stderr
        assert "nothing to create, change or delete" in result.stdout and PLAN_HINT not in result.stderr
        assert calls.index(f"bundle plan -o json {args}") + 1 == calls.index(f"bundle deploy {args}")
        assert "Done. App: https://ecg12-demo.example.org" in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_uses_the_bundles_resolved_values(tmp_path):
    """A value only in .databricks/bundle/full/variable-overrides.json is the one the script's own
    checks and lookups use (the app it reads, the endpoints it grants), as for the bundle; a
    BUNDLE_VAR_<name> wins over the file, and a flag (passed as --var) over both."""
    overrides = {"catalog": "file_cat", "warehouse_id": "file_wh", "app_name": "file-app", "endpoint_prefix": "file_pfx"}
    result, calls = _run_deploy_script(tmp_path / "file", overrides=overrides)
    assert result.returncode == 0, result.stderr
    assert "bundle validate --strict -o json -t full -p prof" in calls           # no --var: all from the file
    assert "apps get file-app -p prof -o json" in calls and "Done. App: https://file-app.example.org" in result.stdout
    assert {"serving-endpoints get file_pfx_arr -p prof -o json", "serving-endpoints get file_pfx_afib -p prof -o json"} <= set(calls)
    assert "catalog.schema: file_cat.biosignals" in result.stdout

    result, calls = _run_deploy_script(tmp_path / "flags", "--app-name", "flag-app", "--endpoint-prefix", "flag_pfx",
                                       overrides=overrides)
    assert result.returncode == 0, result.stderr
    assert "apps get flag-app -p prof -o json" in calls and not [c for c in calls if "file-app" in c]
    assert "serving-endpoints get flag_pfx_arr -p prof -o json" in calls and not [c for c in calls if "file_pfx" in c]

    result, calls = _run_deploy_script(tmp_path / "env", overrides=overrides, env={"BUNDLE_VAR_app_name": "env-app"})
    assert result.returncode == 0, result.stderr
    assert "apps get env-app -p prof -o json" in calls and not [c for c in calls if "file-app" in c]
    assert "serving-endpoints get file_pfx_arr -p prof -o json" in calls          # no BUNDLE_VAR: still the file's

    result, calls = _run_deploy_script(tmp_path / "env-and-flag", "--app-name", "flag-app", overrides=overrides,
                                       env={"BUNDLE_VAR_app_name": "env-app"})
    assert result.returncode == 0, result.stderr
    assert "apps get flag-app -p prof -o json" in calls and not [c for c in calls if "env-app" in c]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_keeps_a_validate_warning_visible_and_out_of_the_values(tmp_path):
    """A warning `bundle validate` writes to stderr reaches the terminal, and the values the script
    reads come from the JSON on stdout, unaffected by it."""
    warning = "Warning: a made-up validate warning on stderr"
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", "--app-name", "warned-app",
                                       env={"FAKE_VALIDATE_WARNING": warning})
    assert result.returncode == 0, result.stderr
    assert warning in result.stderr and warning not in result.stdout
    assert "catalog.schema: cat.biosignals; app: warned-app" in result.stdout
    assert "apps get warned-app -p prof -o json" in calls


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("embed", [True, False], ids=["embed-credentials", "viewer-credentials"])
def test_deploy_script_republishes_the_dashboard_after_daily(tmp_path, embed):
    """With --run-daily, step 6 republishes the bundle's dashboard once, right after the DAILY run and
    before the app's steps, so its Ask Genie sees the tables SETUP and DAILY created: the id from
    `bundle summary`, the resolved warehouse (here only in the overrides file) and the resolved
    embed_credentials sent in an explicit JSON body either way (true or false), so the republish
    never depends on how a CLI version sends a false flag (0.280.0 left it out, and the API's
    default is true)."""
    overrides = {"catalog": "cat", "warehouse_id": "file_wh", "embed_credentials": embed}
    result, calls = _run_deploy_script(tmp_path, "--run-daily", overrides=overrides, env={"FAKE_DASHBOARD_ID": "dash-9"})
    assert result.returncode == 0, result.stderr
    publishes = [c for c in calls if c.startswith("lakeview publish")]
    expected = f'lakeview publish dash-9 --json {{"embed_credentials":{str(embed).lower()},"warehouse_id":"file_wh"}} -p prof'
    assert publishes == [expected], publishes
    daily = calls.index("bundle run ecg12_afib_daily -t full -p prof")
    assert daily < calls.index("bundle summary -o json -t full -p prof") < calls.index(expected)
    assert calls.index(expected) < calls.index("apps get ecg12-demo -p prof -o json")
    assert "republished dashboard dash-9, so its Ask Genie sees the tables SETUP and DAILY created" in result.stdout
    assert "republish once" not in result.stdout          # nothing to repeat after it


def _publish_request_bodies(tmp_path, calls):
    """Each logged `lakeview publish` call (without its -p) run by the installed Databricks CLI
    against a local stand-in workspace (no profile, no config file); the JSON body of each publish
    request the CLI sent."""
    bodies = []

    class Workspace(BaseHTTPRequestHandler):
        def _reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.command == "POST" and self.path.endswith("/published"):
                bodies.append(json.loads(body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = _reply

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Workspace)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "DATABRICKS_HOST": f"http://127.0.0.1:{server.server_port}",
           "DATABRICKS_TOKEN": "stand-in", "DATABRICKS_CONFIG_FILE": str(tmp_path / "no-config")}
    try:
        for call in calls:
            args = call.split(" ")
            args = args[:args.index("-p")]
            subprocess.run(["databricks", *args], env=env, capture_output=True, timeout=60, check=True)
    finally:
        server.shutdown()
        server.server_close()
    return bodies


def _installed_cli_version():
    """The installed Databricks CLI's version (0 when its --version names none)."""
    reply = subprocess.run(["databricks", "--version"], capture_output=True, text=True, timeout=60, check=False).stdout
    found = re.search(r"[0-9]+\.[0-9]+\.[0-9]+", reply)
    return Version(found.group()) if found else Version("0")


@pytest.mark.skipif(shutil.which("jq") is None or shutil.which("databricks") is None,
                    reason="needs jq and the Databricks CLI")
def test_republish_sends_embed_credentials_true_and_false_on_the_wire(tmp_path):
    """The publish call deploy.sh makes, run by the real CLI against a local stand-in workspace:
    the request body carries embed_credentials as given, false included (CLI 0.280.0's
    --embed-credentials=false sent no embed_credentials at all, and the API's default is true),
    and the resolved warehouse."""
    if _installed_cli_version() < Version("1.23.0"):
        pytest.skip("installed Databricks CLI is older than deploy.sh's 1.23.0")
    publishes = []
    for embed in (True, False):
        overrides = {"catalog": "cat", "warehouse_id": "file_wh", "embed_credentials": embed}
        result, calls = _run_deploy_script(tmp_path / str(embed), "--run-daily", overrides=overrides,
                                           env={"FAKE_DASHBOARD_ID": "dash-9"})
        assert result.returncode == 0, result.stderr
        publishes += [c for c in calls if c.startswith("lakeview publish")]
    assert _publish_request_bodies(tmp_path, publishes) == [
        {"embed_credentials": True, "warehouse_id": "file_wh"}, {"embed_credentials": False, "warehouse_id": "file_wh"}]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_republishes_before_an_app_step_can_fail(tmp_path):
    """The republish comes right after DAILY: an app step that fails afterwards (here the app has no
    service principal yet, step 7) stops the script, with the dashboard already republished."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", "--run-daily",
                                       env={"FAKE_DASHBOARD_ID": "dash-9", "FAKE_APP_SP": ""})
    assert result.returncode == 1 and "has no service principal yet" in result.stderr, result.stderr
    assert "==> 7/9 grant the app's service principal CAN_QUERY" in result.stdout
    assert "republished dashboard dash-9" in result.stdout
    assert [c for c in calls if c.startswith("lakeview publish")] and not [c for c in calls if c.startswith("bundle run ecg12_afib_app")]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_republish_failure_only_warns(tmp_path):
    """A failed republish warns with the command to run by hand and the script still finishes."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", "--run-daily",
                                       env={"PUBLISH_FAILS": "1", "FAKE_DASHBOARD_ID": "dash-9"})
    assert result.returncode == 0, result.stderr
    assert len([c for c in calls if c.startswith("lakeview publish")]) == 1
    assert "PERMISSION_DENIED: cannot publish" in result.stderr
    assert "WARNING: republishing the dashboard failed" in result.stderr
    assert "  databricks lakeview publish dash-9 --json '{\"embed_credentials\":true,\"warehouse_id\":\"wh\"}' -p prof" in result.stderr
    assert "deploy.sh failed during" not in result.stderr and "Done. App: " in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("env", [{"SUMMARY_FAILS": "1"}, {"FAKE_DASHBOARD_ID": ""}], ids=["summary-fails", "no-dashboard-id"])
def test_deploy_script_without_a_dashboard_id_warns_with_the_manual_command(tmp_path, env):
    """`bundle summary` failing, or naming no dashboard id: no publish call, a warning with the manual
    command (a placeholder id, and how to get it with the same bundle arguments, --var included, so
    it works for a deployment given by flags only), and the script still finishes."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", "--run-daily", env=env)
    assert result.returncode == 0, result.stderr
    assert not [c for c in calls if c.startswith("lakeview publish")]
    assert "WARNING: could not read the dashboard's id from the bundle, so it was not republished" in result.stderr
    assert "  databricks lakeview publish <dashboard-id> --json '{\"embed_credentials\":true,\"warehouse_id\":\"wh\"}' -p prof" in result.stderr
    assert ("(<dashboard-id>: databricks bundle summary -o json -t full -p prof --var catalog=cat --var warehouse_id=wh"
            " | jq -r '.resources.dashboards.") in result.stderr
    assert "deploy.sh failed during" not in result.stderr and "Done. App: " in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_without_daily_prints_the_republish_command(tmp_path):
    """Without --run-daily the DAILY job's tables may not exist yet: no publish call, and the command
    to run once DAILY has run is printed in step 6 and again at the end."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh",
                                       env={"FAKE_DASHBOARD_ID": "dash-9"})
    assert result.returncode == 0, result.stderr
    assert not [c for c in calls if c.startswith("lakeview publish")]
    command = "  databricks lakeview publish dash-9 --json '{\"embed_credentials\":true,\"warehouse_id\":\"wh\"}' -p prof"
    assert "Once DAILY has run (now, if it ran before), republish once so Ask Genie works:" in result.stdout
    assert result.stdout.count(command) == 2 and result.stdout.rstrip().endswith(command.strip())   # step 6, and again at the end


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
def test_deploy_script_checks_the_resolved_values_before_deploying(tmp_path):
    """No catalog anywhere: validate fails, with the hint and the step's summary. A schema from the
    overrides file that the jobs would refuse stops the script before the plan and the deploy."""
    result, calls = _run_deploy_script(tmp_path / "none", "--warehouse-id", "wh")
    assert result.returncode == 1
    assert "no value assigned to required variable catalog" in result.stderr
    assert "--catalog / --warehouse-id, BUNDLE_VAR_catalog" in result.stderr
    assert "ERROR: deploy.sh failed during: 3/9 bundle validate and plan" in result.stderr
    result, calls = _run_deploy_script(tmp_path / "bad", overrides={"catalog": "c", "warehouse_id": "w", "schema": "my-schema"})
    assert result.returncode == 1 and "ERROR: invalid schema: schema='my-schema'" in result.stderr, result.stderr
    assert not [c for c in calls if c.startswith(("bundle plan", "bundle deploy"))]


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("flag, value, variable", [
    ("--catalog", "bad-cat", "catalog"), ("--schema", "my-schema", "schema"),
    ("--warehouse-id", "my warehouse", "warehouse_id"), ("--endpoint-prefix", "bad prefix", "endpoint_prefix"),
    ("--mlflow-experiment", "biosignals-ecg12-afib", "mlflow_experiment")])
def test_deploy_script_checks_the_flags_before_building_the_app(tmp_path, flag, value, variable):
    """A flag value the jobs or the bundle would refuse stops the script in its argument check, with
    the same message the check on the resolved values gives (one check for both), before step 1's
    CLI calls and before the app is built."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", flag, value)
    assert result.returncode == 2, result.stderr
    assert f"ERROR: invalid {variable}: " in result.stderr and repr(value) in result.stderr, result.stderr
    assert calls == [] and "==> 2/9" not in result.stdout and "==> 1/9" not in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("flags, flag", [(("--catalog",), "--catalog"), (("--catalog", "--warehouse-id", "wh"), "--catalog"),
                                         (("--warehouse-id", "wh", "--app-name"), "--app-name"), (("-p",), "-p")],
                         ids=["last-flag", "followed-by-a-flag", "last-of-several", "profile"])
def test_deploy_script_stops_on_a_flag_with_no_value(tmp_path, flags, flag):
    """A flag that takes a value, given none (it is last, or the next argument is another flag),
    stops the script in its argument check with the flag's name, instead of taking the next flag as
    its value or stopping with no message."""
    result, calls = _run_deploy_script(tmp_path, *flags)
    assert result.returncode == 2, result.stderr
    assert f"ERROR: {flag} needs a value" in result.stderr, result.stderr
    assert calls == [] and "==> 1/9" not in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="deploy.sh needs jq")
@pytest.mark.parametrize("flags, env, warned", [
    ((), {}, True), (("--yes",), {}, True),
    (("--embed-credentials", "false"), {}, False), (("--viewer-group", "ecg-team"), {}, False),
    ((), {"BUNDLE_VAR_embed_credentials": "false"}, False), ((), {"BUNDLE_VAR_viewer_group": "ecg-team"}, False)],
    ids=["defaults", "defaults-yes", "embed-false", "other-group", "embed-false-env", "other-group-env"])
def test_deploy_script_warns_when_the_dashboard_is_shared_with_everyone_as_the_deployer(tmp_path, flags, env, warned):
    """With the resolved values embed_credentials true and viewer_group users (the defaults), step 3
    prints one warning naming the real-data settings and docs/dashboard.md; with either changed (a
    flag or BUNDLE_VAR_<name>) it prints none. The deploy goes on in every case, with no terminal."""
    result, calls = _run_deploy_script(tmp_path, "--catalog", "cat", "--warehouse-id", "wh", *flags, env=env)
    assert result.returncode == 0, result.stderr
    assert [c for c in calls if c.startswith("bundle deploy")]
    assert result.stderr.count(SHARED_DASHBOARD_WARNING) == (1 if warned else 0), result.stderr
    if warned:
        assert ("set embed_credentials to false and viewer_group to a narrower group (docs/dashboard.md)."
                in result.stderr)


# remove-run-history.sh: the experiment this copy's SETUP job logs to (per copy since the default
# names the target and schema) and the name every copy shared before.
OWN_EXPERIMENT = "/Users/someone@example.org/mlflow_experiments/biosignals/biosignals-ecg12-afib-no_app-biosignals"
SHARED_EXPERIMENT = "/Users/someone@example.org/mlflow_experiments/biosignals/biosignals-ecg12-afib"
CUSTOM_EXPERIMENT = "/Users/someone@example.org/mlflow_experiments/own/history"   # a name set by hand
# This copy's bundle root path, in the stand-in SETUP job's deployment_id parameter.
OWN_ROOT = "/Workspace/Users/someone@example.org/.bundle/biosignals-ecg12-afib/no_app"
PREVIEW = ("-t", "no_app", "-p", "prof")                 # the default: checks and reports, deletes nothing
DELETE = (*PREVIEW, "--delete")


def _run_remove_run_history(tmp_path, *flags, **fake):
    """remove-run-history.sh on a copy of itself with the CLI stand-in. `fake` sets the stand-in's
    FAKE_* / FAIL_ON environment (FAKE_EXPERIMENT defaults to OWN_EXPERIMENT, FAKE_EXPERIMENT_ID to
    exp-1, FAKE_RUN_JOBS to two runs of job 123, the stand-in's SETUP job). Without flags it runs with
    PREVIEW, the script's default. Returns (result, CLI calls)."""
    root, bin_dir = tmp_path / "project", tmp_path / "bin"
    for path, text in ((bin_dir / "databricks", STUB_DATABRICKS),
                       (root / "remove-run-history.sh", (DEMO_ROOT / "remove-run-history.sh").read_text())):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    log = tmp_path / "databricks.log"
    log.write_text("")
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin:{Path(shutil.which('jq')).parent}:{Path(sys.executable).parent}",
           "HOME": str(tmp_path), "DATABRICKS_LOG": str(log), "FAKE_EXPERIMENT": OWN_EXPERIMENT,
           "FAKE_EXPERIMENT_ID": "exp-1", "FAKE_RUN_JOBS": '["123", "123"]', **fake}
    result = subprocess.run(["bash", str(root / "remove-run-history.sh"), *(flags or PREVIEW)],
                            capture_output=True, text=True, env=env, timeout=60, check=False)
    return result, log.read_text().splitlines()


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
def test_remove_run_history_deletes_the_experiment_of_this_copys_setup_job(tmp_path):
    """The normal case, with --delete: the deployed SETUP job's experiment, every run made by that job,
    is deleted; the script prints its id and the restore command. The path comes from the deployed
    job, and the --var values reach `bundle summary`."""
    result, calls = _run_remove_run_history(tmp_path, "-t", "no_app", "-p", "my prof", "--var", "catalog=cat", "--delete")
    assert result.returncode == 0, result.stderr
    assert calls[0] == "bundle summary -t no_app --var catalog=cat -o json -p my prof"
    assert calls[1] == "jobs get 123 -p my prof -o json"
    assert f"name = '{OWN_EXPERIMENT}'" in calls[2] and "--view-type ACTIVE_ONLY" in calls[2]
    assert calls[3] == "current-user me -o json -p my prof"
    assert '"experiment_ids":["exp-1"]' in calls[4] and '"run_view_type":"ALL"' in calls[4]
    assert calls[5] == "experiments delete-experiment exp-1 -p my prof"
    assert f"Deleted this copy's run history: {OWN_EXPERIMENT} (experiment id exp-1, 2 runs)." in result.stdout
    assert "databricks experiments restore-experiment exp-1 -p my\\ prof" in result.stdout
    # A restored experiment comes back in the home folder: the command that moves it back.
    folder = OWN_EXPERIMENT.rpartition("/")[0]
    assert (f"databricks workspace mkdirs {folder} -p my\\ prof && databricks experiments update-experiment exp-1 "
            f"--new-name {OWN_EXPERIMENT} -p my\\ prof") in result.stdout
    # Its folder, now empty, goes too: listed first, then deleted without --recursive.
    assert calls[6:] == [f"workspace list {folder} -p my prof -o json", f"workspace delete {folder} -p my prof"]
    assert f"Removed the folder {folder}: it was empty." in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
def test_remove_run_history_leaves_a_folder_that_holds_anything_else(tmp_path):
    """The experiment's folder stays when anything else is in it; nothing above it is looked at."""
    result, calls = _run_remove_run_history(tmp_path, *DELETE, FAKE_FOLDER_ITEMS="2")
    assert result.returncode == 0, result.stderr
    assert "it still holds 2 other item(s)" in result.stdout
    assert not [c for c in calls if c.startswith("workspace delete")]
    assert [c for c in calls if c.startswith("workspace list")] == [f"workspace list {OWN_EXPERIMENT.rpartition('/')[0]} -p prof -o json"]


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("fail_on", ["workspace list", "workspace delete"])
def test_remove_run_history_only_warns_when_the_folder_cannot_be_checked_or_removed(tmp_path, fail_on):
    """The run history is already deleted, so a failure with its folder only warns and keeps the folder."""
    result, _calls = _run_remove_run_history(tmp_path, *DELETE, FAIL_ON=fail_on)
    assert result.returncode == 0, result.stderr
    assert "Deleted this copy's run history" in result.stdout
    assert "WARNING: left the folder" in result.stderr and "PERMISSION_DENIED" in result.stderr


DEFAULT_FOLDER = "/Users/someone@example.org/mlflow_experiments/biosignals"   # for the stand-in's user


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("experiment, removed", [
    (f"{DEFAULT_FOLDER}/biosignals-ecg12-afib-no_app-biosignals", True),
    (f"/Workspace{DEFAULT_FOLDER}/biosignals-ecg12-afib-no_app-biosignals", True),     # the /Workspace alias
    ("/Users//someone@example.org///mlflow_experiments/biosignals/x", True),          # repeated slashes
    (f"{DEFAULT_FOLDER}//x", True),                                                    # a trailing slash
    ("/Users/someone@example.org/own-history", False),                                 # home folder
    ("/Workspace/Users/someone@example.org/own-history", False),
    ("/Workspace/Shared/team/own-history", False),
    ("/Shared/team/own-history", False),
    ("/Users/someone@example.org/mlflow_experiments/own/x", False),                    # a custom path's folder
    ("/Users/other@example.org/mlflow_experiments/biosignals/x", False),               # another user's default
    (f"{DEFAULT_FOLDER}/../biosignals/x", False),                                      # a .. component
    (f"{DEFAULT_FOLDER}/./x", False),                                                  # a . component
])
def test_remove_run_history_removes_only_the_default_folder(tmp_path, experiment, removed):
    """After the delete, only the project default's folder of the user running the script is ever
    listed and removed (non-recursively, as the canonical /Users/... path); any other folder stays
    untouched, with a message."""
    result, calls = _run_remove_run_history(tmp_path, *DELETE, FAKE_EXPERIMENT=experiment)
    assert result.returncode == 0, result.stderr
    assert "Deleted this copy's run history" in result.stdout
    workspace = [c for c in calls if c.startswith("workspace")]
    if removed:
        assert workspace == [f"workspace list {DEFAULT_FOLDER} -p prof -o json", f"workspace delete {DEFAULT_FOLDER} -p prof"]
    else:
        assert workspace == [] and f"only {DEFAULT_FOLDER}, the project's default, is ever removed" in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("flags, rerun", [
    (PREVIEW, "./remove-run-history.sh -t no_app -p prof --delete"),
    (("-t", "no_app", "-p", "my prof", "--var", "catalog=my cat", "--var=schema=s"),
     "./remove-run-history.sh -t no_app -p my\\ prof --var catalog=my\\ cat --var=schema=s --delete"),
])
def test_remove_run_history_by_default_reports_and_deletes_nothing(tmp_path, flags, rerun):
    """Without --delete the script makes the same checks, says what it would delete, and prints the
    exact command (the same flags, shell-quoted, plus --delete) that deletes; no delete of any kind."""
    result, calls = _run_remove_run_history(tmp_path, *flags)
    assert result.returncode == 0, result.stderr
    assert (f"Preview: would delete this copy's run history: {OWN_EXPERIMENT} (experiment id exp-1, 2 runs, "
            "all this copy's)") in result.stdout, result.stdout
    assert "Nothing was deleted." in result.stdout and f"To delete it, run: {rerun}" in result.stdout
    assert not [c for c in calls if "delete" in c or c.startswith("workspace")]


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("delete", [True, False])
def test_remove_run_history_deletes_this_copys_runs_across_a_redeploy(tmp_path, delete):
    """After a destroy and a redeploy, older runs come from an earlier SETUP job, but they carry this
    copy's deployment tag (any workspace id, the same bundle root path): the history is this copy's
    and is deleted with --delete, and previewed without it."""
    earlier = {"job": "111", "deployment": f"5555:{OWN_ROOT}"}
    result, calls = _run_remove_run_history(tmp_path, *(DELETE if delete else PREVIEW),
                                            FAKE_RUN_JOBS=json.dumps([earlier, earlier, "123"]))
    assert result.returncode == 0, result.stderr
    if delete:
        assert f"Deleted this copy's run history: {OWN_EXPERIMENT} (experiment id exp-1, 3 runs)." in result.stdout
        assert "experiments delete-experiment exp-1 -p prof" in calls
    else:
        assert (f"Preview: would delete this copy's run history: {OWN_EXPERIMENT} (experiment id exp-1, 3 runs, "
                "all this copy's)") in result.stdout, result.stdout
        assert not [c for c in calls if "delete" in c]


def test_setup_runs_carry_the_deployment_tag_the_teardown_script_reads():
    """One tag key: remove-run-history.sh's DEPLOYMENT_TAG is config.DEPLOYMENT_RUN_TAG, and every
    notebook that starts MLflow runs (02_, 03_, 04_) reads the deployment_id parameter and sets the
    tag from config.deployment_run_tags (test_setup_flow_local.py checks the runs carry it)."""
    script = (DEMO_ROOT / "remove-run-history.sh").read_text()
    assert f'DEPLOYMENT_TAG="{config.DEPLOYMENT_RUN_TAG}"' in script and '--arg tag "$DEPLOYMENT_TAG"' in script
    for notebook in ("02_train_arr_model.py", "03_train_afib_model.py", "04_validate_and_promote.py"):
        code = (DEMO_ROOT / "workflow" / notebook).read_text()
        made = code.index("deployment_tags = config.deployment_run_tags(dbutils.widgets.get(config.DEPLOYMENT_ID_PARAM))")
        assert made < code.index("mlflow.start_run(") and "**deployment_tags})" in code, notebook
    assert config.deployment_run_tags("1:/root") == {config.DEPLOYMENT_RUN_TAG: "1:/root"}
    with pytest.raises(ValueError):
        config.deployment_run_tags("{{workspace.id}}:/root")


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
def test_remove_run_history_deletes_a_custom_name_whose_runs_are_all_this_setup_jobs(tmp_path):
    """Any name (here one set by hand) is this copy's when every run came from this copy's SETUP job."""
    result, _calls = _run_remove_run_history(tmp_path, *PREVIEW, FAKE_EXPERIMENT=CUSTOM_EXPERIMENT)
    assert result.returncode == 0, result.stderr
    assert (f"Preview: would delete this copy's run history: {CUSTOM_EXPERIMENT} (experiment id exp-1, 2 runs, "
            "all this copy's)") in result.stdout, result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("deployed, stored", [(f"/Workspace{OWN_EXPERIMENT}", OWN_EXPERIMENT),
                                              (OWN_EXPERIMENT, f"/Workspace{OWN_EXPERIMENT}"),
                                              (f"/Workspace{OWN_EXPERIMENT}", f"/Workspace{OWN_EXPERIMENT}")])
def test_remove_run_history_finds_the_experiment_with_or_without_workspace(tmp_path, deployed, stored):
    """The job's path and the name MLflow stores may differ by a leading /Workspace (the same folder):
    the script searches both forms and deletes the one it finds, as this copy's default."""
    result, calls = _run_remove_run_history(tmp_path, *DELETE, FAKE_EXPERIMENT=deployed, FAKE_STORED_NAME=stored,
                                            FAKE_RUN_JOBS='["123"]')
    assert result.returncode == 0, result.stderr
    searches = [c for c in calls if c.startswith("experiments search-experiments")]
    assert f"name = '{OWN_EXPERIMENT}'" in searches[0]
    assert len(searches) == (1 if stored == OWN_EXPERIMENT else 2)
    assert "experiments delete-experiment exp-1 -p prof" in calls


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("fake, message", [
    ({"FAKE_EXPERIMENT": SHARED_EXPERIMENT}, "Kept your run history: other copies may use it"),
    ({"FAKE_EXPERIMENT": "/Users/someone@example.org/biosignals-ecg12-afib"}, "Kept your run history: other copies may use it"),
    # Any name, this copy's default included (another copy can point its mlflow_experiment at it): a
    # run of another job, a run with no tag, or a run tagged with another copy's deployment is kept.
    *(({"FAKE_EXPERIMENT": name, "FAKE_RUN_JOBS": jobs}, "has runs that are not this copy's: run-1.")
      for name in (OWN_EXPERIMENT, CUSTOM_EXPERIMENT)
      for jobs in ('["123", "456"]', '["123", null]',
                   json.dumps(["123", {"job": "999", "deployment": f"1111:{OWN_ROOT.replace('someone@', 'other@')}"}]),
                   json.dumps(["123", {"job": "999", "deployment": f"1111:{OWN_ROOT.replace('no_app', 'full')}"}]))),
    ({"FAKE_SETUP_JOB_ID": ""}, "Kept your run history: this copy's SETUP job (target no_app) is not deployed"),
    ({"FAKE_JOB_GONE": "1"}, "Kept your run history: this copy's SETUP job (123) no longer exists"),
    ({"FAKE_EXPERIMENT": "/Users/o'brien@example.org/x/y"}, "Kept your run history: its name has a quote in it"),
    ({"FAKE_EXPERIMENT_ID": ""}, f"No run history to remove: {OWN_EXPERIMENT} does not exist (or was already deleted)."),
    ({"FAKE_RUN_JOBS": "[]"}, f"No run history to remove: {OWN_EXPERIMENT} has no runs. Left as it is."),
])
@pytest.mark.parametrize("delete", [True, False])
def test_remove_run_history_keeps_what_may_not_be_this_copys(tmp_path, fake, message, delete):
    """When it is not sure the experiment is this copy's alone (the old shared name, a run of another
    job or of none, no deployed SETUP job), or there is nothing to delete, the script deletes nothing,
    says why and ends without an error, so the teardown goes on, with --delete or without it (then
    marked as a preview). Where it cannot check, it says how to delete by hand."""
    result, calls = _run_remove_run_history(tmp_path, *(DELETE if delete else PREVIEW), **fake)
    assert result.returncode == 0, result.stderr
    if not delete:
        message = message.replace("Kept your", "Preview: would keep your").replace("No run", "Preview: No run")
        assert result.stdout.startswith("Preview: "), result.stdout
    assert message in result.stdout, result.stdout
    assert not [c for c in calls if "delete" in c or c.startswith("workspace")]
    if "not this copy's" in message:          # it found the experiment: the exact command
        assert "delete it with: databricks experiments delete-experiment exp-1 -p prof" in result.stdout
    elif message.startswith("Kept"):
        assert "To delete it by hand: open Experiments in the workspace" in result.stdout
    assert "To delete it, run:" not in result.stdout


@pytest.mark.skipif(shutil.which("jq") is None, reason="remove-run-history.sh needs jq")
@pytest.mark.parametrize("flags, fail_on", [
    *((flags, fail_on) for flags in (DELETE, PREVIEW)
      for fail_on in ("bundle summary", "jobs get", "experiments search-experiments", "experiments search-runs",
                      "current-user me")),
    (DELETE, "experiments delete-experiment"),
])
def test_remove_run_history_stops_with_databricks_message_on_an_error(tmp_path, flags, fail_on):
    """Any other failure (here PERMISSION_DENIED) stops the script with Databricks' message, and no
    later call is made, with --delete or without it."""
    result, calls = _run_remove_run_history(tmp_path, *flags, FAIL_ON=fail_on)
    assert result.returncode == 1, result.stdout
    assert "PERMISSION_DENIED" in result.stderr and "Nothing was deleted." in result.stderr, result.stderr
    assert calls[-1].startswith(fail_on) and "Deleted" not in result.stdout


@pytest.mark.parametrize("flags", [("-p", "prof"), ("-t", "no_app"), ("-t", "no_app", "-p"), ("-t", "no_app", "-p", "prof", "--bad"),
                                   ("-p", "prof", "--delete"), (*PREVIEW, "--dry-run")])
def test_remove_run_history_needs_its_target_and_profile(tmp_path, flags):
    """Without -t and -p (or with an unknown argument, such as the removed --dry-run) the script stops
    before any CLI call."""
    result, calls = _run_remove_run_history(tmp_path, *flags)
    assert result.returncode == 2 and "ERROR:" in result.stderr and calls == []


def test_remove_run_history_help_says_it_deletes_only_with_delete(tmp_path):
    """-h starts with: it previews by default and deletes only with --delete; then the usage. It
    calls nothing."""
    result, calls = _run_remove_run_history(tmp_path, "-h")
    assert result.returncode == 0 and calls == []
    assert result.stdout.startswith("Previews by default; deletes only with --delete"), result.stdout
    assert "[--delete]" in result.stdout


def test_remove_after_tags_the_jobs_with_no_date_committed():
    """remove_after (empty by default: no date ships) is the removeAfter tag on every taggable bundle
    resource, set once in presets.tags; deploy.sh --remove-after forwards a YYYY-MM-DD date to it.
    The SDK-created serving endpoints get it from the SETUP job: 05_ checks the date's format before
    changing any endpoint, tags both endpoints only when it is set, and never deletes the tag."""
    bundle = _bundle()
    variable = bundle["variables"]["remove_after"]
    assert variable["default"] == "" and "type" not in variable          # a plain string: --var / BUNDLE_VAR_
    assert "YYYY-MM-DD" in variable["description"]
    assert bundle["presets"] == {"tags": {"removeAfter": "${var.remove_after}"}}
    assert all("presets" not in target for target in bundle["targets"].values())
    for path, job in _jobs().values():
        assert "tags" not in job, path.name                     # the jobs take presets.tags as they are
    setup, daily = _jobs()["ecg12_afib_setup"][1], _jobs()["ecg12_afib_daily"][1]
    assert {p["name"]: p["default"] for p in setup["parameters"]}["remove_after"] == "${var.remove_after}"
    assert "remove_after" not in {p["name"] for p in daily["parameters"]}      # DAILY creates no endpoint
    serve = "\n".join("" if line.startswith("# MAGIC") else line
                      for line in (DEMO_ROOT / "workflow" / "05_serve_endpoints.py").read_text().splitlines())
    assert 'dbutils.widgets.text("remove_after", "", ' in serve               # optional: empty is valid
    # Read from the parameter, and only there: a hard-coded value can't silently disable the tagging.
    assert re.findall(r"^remove_after\s*=.*$", serve, re.MULTILINE) == ['remove_after = dbutils.widgets.get("remove_after").strip()']
    check = 'if remove_after and not re.fullmatch(r"\\d{4}-\\d{2}-\\d{2}", remove_after):'
    assert check in serve and serve.index(check) < serve.index("deployed[endpoint_name] = deploy(model_name, endpoint_name, existing)")
    tag = 'tag_endpoint(endpoint_name, "removeAfter", remove_after)'
    assert serve.count(tag) == 1 and "delete_tags" not in serve
    assert serve.count("w.serving_endpoints.patch(name=name, add_tags=[EndpointTag(key=key, value=value)])") == 1
    tagging = serve[serve.index("\nif remove_after:\n"):]
    assert tagging.index("for _, endpoint_name in SERVED:") < tagging.index(tag) < tagging.index("\nelse:\n")
    assert serve.index("w.serving_endpoints.put_ai_gateway(") < serve.index(tag)     # after the endpoints exist
    # No committed file sets the tag to a date (the docs show a placeholder).
    dated = re.compile(r"remove[_-]?after\W{0,4}\d{4}-\d{2}-\d{2}", re.IGNORECASE)
    for path in _project_files():
        assert not dated.search(path.read_text()), path.relative_to(DEMO_ROOT)

    script = (DEMO_ROOT / "deploy.sh").read_text()
    assert "--remove-after YYYY-MM-DD" in script and '--var "remove_after=$REMOVE_AFTER"' in script
    for value in ("2030-1-31", "20300131", "2030-01-31x", "31-01-2030"):
        # Fails in the argument check, before any command or CLI call.
        result = subprocess.run(["bash", str(DEMO_ROOT / "deploy.sh"), "-p", "unused", "--catalog", "c",
                                 "--warehouse-id", "w", "--remove-after", value],
                                capture_output=True, text=True, check=False)
        assert result.returncode == 2, value
        assert f"ERROR: invalid remove_after: remove_after='{value}': takes a date YYYY-MM-DD" in result.stderr, value


def _jobs():
    jobs = {}
    for path in sorted((DEMO_ROOT / "resources").glob("*.job.yml")):
        for key, job in yaml.safe_load(path.read_text())["resources"]["jobs"].items():
            jobs[key] = (path, job)
    return jobs


def test_two_jobs_with_the_expected_dags():
    """SETUP: data -> {train arr, train afib} -> validation gate -> serve. DAILY: generate -> triage -> classify."""
    jobs = _jobs()
    assert sorted(jobs) == ["ecg12_afib_daily", "ecg12_afib_setup"]
    dags = {key: {t["task_key"]: (Path(t["notebook_task"]["notebook_path"]).name,
                                  sorted(d["task_key"] for d in t.get("depends_on", [])))
                  for t in job["tasks"]}
            for key, (_, job) in jobs.items()}
    assert dags["ecg12_afib_setup"] == {
        "generate_training_data": ("01_generate_training_data.py", []),
        "train_arr_model": ("02_train_arr_model.py", ["generate_training_data"]),
        "train_afib_model": ("03_train_afib_model.py", ["generate_training_data"]),
        "validate_and_promote": ("04_validate_and_promote.py", ["train_afib_model", "train_arr_model"]),
        "serve_endpoints": ("05_serve_endpoints.py", ["validate_and_promote"]),
    }
    assert dags["ecg12_afib_daily"] == {
        "simulate_incoming_batch": ("06_generate_batch_data.py", []),
        "arr_triage": ("07_arr_triage.py", ["simulate_incoming_batch"]),
        "afib_classify": ("08_afib_classify.py", ["arr_triage"]),
    }
    # The gate and serving run only when everything upstream succeeded (no run_if override).
    assert all("run_if" not in t for _, job in jobs.values() for t in job["tasks"])


def test_job_tasks_point_at_existing_notebooks_on_serverless():
    for path, job in _jobs().values():
        assert "job_clusters" not in job
        for task in job["tasks"]:
            assert (path.parent / task["notebook_task"]["notebook_path"]).is_file()
            assert not {"existing_cluster_id", "new_cluster", "job_cluster_key"} & set(task)
    setup, daily = _jobs()["ecg12_afib_setup"][1], _jobs()["ecg12_afib_daily"][1]
    # SETUP trains + gates on serverless GPU with the AI v6 environment; every other task, DAILY's
    # driver-side scoring included, runs on standard serverless environment 6, no GPU. Each is named,
    # not the workspace default (which moves to new releases).
    assert {e["environment_key"]: e["spec"] for e in setup["environments"]} == {
        "aiv6": {"base_environment": "workspace-base-environments/databricks_ai_v6"},
        "standard_v6": {"environment_version": "6"}}
    assert {e["environment_key"]: e["spec"] for e in daily["environments"]} == {
        "standard_v6": {"environment_version": "6"}}
    # Only SETUP serves endpoints (05_), so only SETUP gets the endpoint prefix.
    assert {p["name"]: p["default"] for p in setup["parameters"]}["endpoint_prefix"] == "${var.endpoint_prefix}"
    assert "endpoint_prefix" not in {p["name"] for p in daily["parameters"]}
    # Only SETUP logs MLflow runs (02_, 03_, 04_), so only SETUP gets the experiment. It is a plain
    # workspace path, not a bundle-managed experiment, so `bundle destroy` leaves the run history.
    assert {p["name"]: p["default"] for p in setup["parameters"]}[config.MLFLOW_EXPERIMENT_PARAM] == (
        "${var.mlflow_experiment}")
    assert config.MLFLOW_EXPERIMENT_PARAM not in {p["name"] for p in daily["parameters"]}
    for path in [DEMO_ROOT / "databricks.yml", *sorted((DEMO_ROOT / "resources").glob("*.yml"))]:
        resources = (yaml.safe_load(path.read_text()) or {}).get("resources") or {}
        assert "experiments" not in resources, path.name
    params = {p["name"]: p["default"] for p in daily["parameters"]}
    assert params[config.RUN_DATE_PARAM] == "{{job.start_time.iso_date}}"
    # One schema per deployment: both jobs pass the same deployment identity, which 01_ records and
    # 01_ / 06_ (each job's first task) check.
    for job in (setup, daily):
        assert {p["name"]: p["default"] for p in job["parameters"]}[config.DEPLOYMENT_ID_PARAM] == (
            "{{workspace.id}}:${workspace.root_path}")
    for notebook, call in (("01_generate_training_data.py", "uc_io.claim_schema("),
                           ("06_generate_batch_data.py", "uc_io.check_schema_owner(")):
        code = (DEMO_ROOT / "workflow" / notebook).read_text()
        owner_check = code.index(call)
        assert code.index("config.resolve_deployment_id(") < owner_check, notebook
        assert owner_check < min(code.index(write) for write in ("overwrite_table(", "write_date_slice(")
                                 if write in code), notebook
    assert daily["schedule"]["pause_status"] == "PAUSED"

    def accelerators(job):
        return {t["task_key"]: (t.get("environment_key"), t.get("compute", {}).get("hardware_accelerator"))
                for t in job["tasks"]}

    gpu, standard = ("aiv6", "GPU_1xA10"), ("standard_v6", None)
    assert accelerators(daily) == {"simulate_incoming_batch": standard, "arr_triage": standard,
                                   "afib_classify": standard}
    assert accelerators(setup) == {
        "generate_training_data": standard, "train_arr_model": gpu, "train_afib_model": gpu,
        "validate_and_promote": gpu, "serve_endpoints": standard}


def _task_environments():
    """(notebook file name, environment spec as one (key, value) pair) for every job task."""
    for _, job in _jobs().values():
        specs = {e["environment_key"]: e["spec"] for e in job["environments"]}
        for task in job["tasks"]:
            # A task without an environment gets the workspace default, which moves to new releases.
            assert "environment_key" in task, task["task_key"]
            (spec,) = specs[task["environment_key"]].items()
            yield Path(task["notebook_task"]["notebook_path"]).name, spec


def test_no_pip_line_downgrades_what_the_task_environment_ships():
    """Each %pip line only adds packages or moves them up from what the task's environment ships
    (conftest.PREINSTALLED, from the release notes): a lower databricks-sdk or protobuf than the
    environment's stops the Python kernel from restarting (05_ on environment 6 with databricks-sdk
    0.102.0 / protobuf 5.29.6 did). Every package a line names has a recorded version there."""
    checked = set()
    for notebook, spec in _task_environments():
        assert spec in PREINSTALLED, f"{notebook}: record what {spec} ships in conftest.PREINSTALLED"
        for line in pip_lines(DEMO_ROOT / "workflow" / notebook):
            for package, version in pip_pins(line):
                assert package in PREINSTALLED[spec], f"{notebook}: record {package} for {spec}"
                shipped = PREINSTALLED[spec][package]
                assert shipped is None or Version(version) >= Version(shipped), (
                    f"{notebook}: {package}=={version} is below the {shipped} that {spec} ships")
                checked.add(notebook)
    assert checked == {name for name, lines in PIP_LINES.items() if lines}


def _runs(notebook, spec, package):
    """The version of a package a notebook runs: its %pip line's pin, else what its environment ships."""
    pinned = dict(p for line in pip_lines(DEMO_ROOT / "workflow" / notebook) for p in pip_pins(line))
    return pinned.get(package, PREINSTALLED[spec][package])


def test_every_notebook_using_mlflow_runs_the_models_mlflow_version():
    """The training notebooks log with exactly the mlflow version the models' requirements name;
    the gate, serving and batch notebooks run that version or a newer one. Each gets it from its
    %pip line or, with none naming mlflow-skinny, from what its environment ships."""
    (model_mlflow,) = [r.removeprefix("mlflow==") for r in config.MODEL_PIP_REQUIREMENTS if r.startswith("mlflow==")]
    loggers = {"02_train_arr_model.py", "03_train_afib_model.py"}
    users = loggers | {"04_validate_and_promote.py", "05_serve_endpoints.py", "07_arr_triage.py", "08_afib_classify.py"}
    seen = set()
    for notebook, spec in _task_environments():
        if notebook not in users:
            continue
        runs = _runs(notebook, spec, "mlflow-skinny")
        if notebook in loggers:
            assert runs == model_mlflow, f"{notebook} logs with mlflow-skinny {runs}, the models name {model_mlflow}"
        assert Version(runs) >= Version(model_mlflow), f"{notebook} runs mlflow-skinny {runs}"
        seen.add(notebook)
    assert seen == users


def test_every_notebook_running_the_models_runs_their_torch_version():
    """The training notebooks pickle the models with, and the gate and batch notebooks load them
    with, exactly the torch version the models' requirements name (a CUDA build of it counts, as
    in pip: torch==2.11.0 is met by 2.11.0+cu130). 05_ only calls the endpoints."""
    (model_torch,) = [r.removeprefix("torch==") for r in config.MODEL_PIP_REQUIREMENTS if r.startswith("torch==")]
    users = {"02_train_arr_model.py", "03_train_afib_model.py", "04_validate_and_promote.py",
             "07_arr_triage.py", "08_afib_classify.py"}
    seen = set()
    for notebook, spec in _task_environments():
        if notebook in users:
            runs = _runs(notebook, spec, "torch")
            assert runs is not None and Version(runs).public == model_torch, f"{notebook} runs torch {runs}"
            seen.add(notebook)
    assert seen == users


def test_the_test_runner_runs_the_models_torch_and_cloudpickle():
    """run_tests_python311.sh, and the command dev/tests/README.md gives as the same, run the suite
    with the torch and cloudpickle the models are pickled and loaded with, so the local
    pickle-and-load check runs them."""
    models = dict(r.split("==") for r in config.MODEL_PIP_REQUIREMENTS)
    runner = (DEMO_ROOT / "dev" / "tests" / "run_tests_python311.sh").read_text()
    readme = (DEMO_ROOT / "dev" / "tests" / "README.md").read_text()
    (command,) = re.findall(r"```bash\n(uv run --no-project .*?)```", readme, re.DOTALL)
    pins = re.findall(r"--with ([\w.-]+)==(\S+)", runner)
    assert pins == re.findall(r"--with ([\w.-]+)==(\S+)", command)
    for package in ("torch", "cloudpickle"):
        assert dict(pins).get(package) == models[package], f"the runner runs {package} {dict(pins).get(package)}"


def test_installed_mlflow_skinny_accepts_the_environments_sdk_protobuf_and_cloudpickle():
    """A %pip line that installs mlflow-skinny keeps the environment's databricks-sdk, protobuf and
    cloudpickle only when that mlflow-skinny version accepts them (conftest.MLFLOW_SKINNY_REQUIRES,
    from its package metadata); otherwise pip would move them, which stops the Python kernel from
    restarting when it moves databricks-sdk or protobuf down, and changes the cloudpickle the models
    are pickled and loaded with."""
    seen = set()
    for notebook, spec in _task_environments():
        for line in pip_lines(DEMO_ROOT / "workflow" / notebook):
            version = dict(pip_pins(line)).get("mlflow-skinny")
            if version is None:
                continue
            assert version in MLFLOW_SKINNY_REQUIRES, f"{notebook}: record what mlflow-skinny {version} requires"
            for package, allowed in MLFLOW_SKINNY_REQUIRES[version].items():
                runs = _runs(notebook, spec, package)
                assert runs in SpecifierSet(allowed), (
                    f"{notebook}: mlflow-skinny {version} requires {package}{allowed}, {spec} has {runs}")
            seen.add(notebook)
    assert seen == {"02_train_arr_model.py", "03_train_afib_model.py", "04_validate_and_promote.py",
                    "05_serve_endpoints.py", "07_arr_triage.py", "08_afib_classify.py"}


def _string_literals(path):
    """String literals of a Python file (f-string text too, which Python >= 3.12 tokenizes apart)."""
    kinds = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}
    tokens = tokenize.generate_tokens(io.StringIO(path.read_text()).readline)
    return [t.string for t in tokens if t.type in kinds]


def _yaml_scalars(node):
    if isinstance(node, dict):
        return [s for v in node.values() for s in _yaml_scalars(v)]
    if isinstance(node, list):
        return [s for v in node for s in _yaml_scalars(v)]
    return [str(node)]


def test_model_and_endpoint_names_come_only_from_config():
    """No code, job, bundle or app file names a model or endpoint: notebooks, dashboard builder,
    deploy script and app read config.ARR_MODEL_NAME / AFIB_MODEL_NAME and config.endpoint_names
    of the endpoint_prefix parameter. The only literal prefix outside config is the bundle
    variable's default."""
    names = {config.ARR_MODEL_NAME, config.AFIB_MODEL_NAME, config.ENDPOINT_PREFIX, *config.endpoint_names()}
    assert names == {"bio_ecg12", "bio_ecg12_arr", "bio_ecg12_afib"}
    py_files = [p for p in DEMO_ROOT.rglob("*.py") if not SKIP_DIRS & set(p.relative_to(DEMO_ROOT).parts)]
    for path in py_files:
        for literal in _string_literals(path):
            if literal.startswith(('"""', "'''")) or path.name == "config.py":
                continue                                                     # docstring prose
            assert not names & set(re.findall(r"\w+", literal)), f"{path.relative_to(DEMO_ROOT)}: {literal[:80]}"
    for path in [DEMO_ROOT / "databricks.yml", *sorted((DEMO_ROOT / "resources").glob("*.yml"))]:
        bundle = yaml.safe_load(path.read_text())
        if path.name == "databricks.yml":
            bundle["variables"]["endpoint_prefix"].pop("default")             # checked against config above
        for value in _yaml_scalars(bundle):
            assert not names & set(re.findall(r"\w+", value)), path.name
    ui_sources = [p for p in (APP_COPY.parent.parent / "ui").rglob("*.ts*") if "node_modules" not in p.parts]
    assert ui_sources
    for path in ui_sources:
        assert not names & set(re.findall(r"\w+", path.read_text())), path.name


def test_no_hardcoded_schema_outside_config():
    """The UC schema is config.SCHEMA everywhere: no code, job or app file names a schema itself;
    the bundle's `schema` variable defaults to it."""
    py_files = [p for p in DEMO_ROOT.rglob("*.py") if not SKIP_DIRS & set(p.relative_to(DEMO_ROOT).parts)]
    assert len(py_files) > 15
    for path in py_files:
        if path.name == "config.py":
            continue
        for literal in _string_literals(path):
            if not literal.startswith(('"""', "'''")):
                assert literal.strip("'\"") != config.SCHEMA, f"{path.relative_to(DEMO_ROOT)}: {literal}"
    for path in [DEMO_ROOT / "databricks.yml", *sorted((DEMO_ROOT / "resources").glob("*.yml"))]:
        values = _yaml_scalars(yaml.safe_load(path.read_text()))
        assert (config.SCHEMA in values) == (path.name == "databricks.yml"), path.name   # bundle default only
    for path in (APP_COPY.parent.parent / "ui").rglob("*.ts*"):
        assert f'"{config.SCHEMA}"' not in path.read_text(), path.name


# Values that tie a file to one workspace or person. This file is skipped: it defines them.
WORKSPACE_SPECIFIC = {
    "workspace host": re.compile(r"https?://[a-z0-9-]+\.(?:cloud\.databricks\.com|azuredatabricks\.net|gcp\.databricks\.com)"),
    "personal workspace path": re.compile(r"/Users/[^/<\s\"'`]+@"),
    "Databricks email": re.compile(r"[\w.+-]+@databricks\.com"),
    "internal package mirror": re.compile(r"(?:pypi|npm)-proxy"),
    # Not the digits of a decimal number (the 15 after "14." in a float, or before ".5"); an id
    # followed by a plain "." still counts, as in an app URL "<app>-<workspace id>.aws...".
    "workspace or dashboard id": re.compile(r"(?<!\d\.)\b(?:\d{15,16}|[0-9a-f]{32})\b(?!\.\d)"),
}


def test_no_workspace_specific_values_in_committed_files():
    """No host, personal path, email, internal mirror or workspace / dashboard id in any project file,
    lockfiles included (ids are not checked in lockfiles: their hashes look alike), nor in the
    repo-root agent files that point to this project (the skill's two copies and AGENTS.md)."""
    paths = [p for p in _project_files() if p != Path(__file__).resolve()]
    assert len(paths) > 60 and DEMO_ROOT / "app" / "uv.lock" in paths and DEMO_ROOT / "app" / "bun.lock" in paths
    paths += [path for path in REPO_ROOT_FILES[:3] if path.is_file()]   # absent when the project is used alone
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for what, pattern in WORKSPACE_SPECIFIC.items():
                if what == "workspace or dashboard id" and path.suffix in {".lock", ".json"}:
                    continue
                assert not pattern.search(line), f"{what}: {path.relative_to(REPO_ROOT)}:{number}: {line.strip()[:100]}"


DASHBOARD = DEMO_ROOT / "dashboards" / "ecg12_afib.lvdash.json"
BUILDER = DEMO_ROOT / "dashboards" / "build_ecg_demo_dashboard.py"


def test_committed_dashboard_is_what_the_builder_generates():
    result = subprocess.run([sys.executable, "-B", str(BUILDER), "--check"], capture_output=True, text=True,
                            check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_has_separate_batch_and_live_sections_on_bare_tables():
    dashboard = json.loads(DASHBOARD.read_text())
    sql = {d["name"]: "".join(d["queryLines"]) for d in dashboard["datasets"]}
    batch = {"funnel", "arrivals", "triage_accuracy", "prob_hist", "trend", "afib_by_age", "worklist"}
    live = {"live_requests", "live_predictions", "live_warmups"}
    assert set(sql) == batch | live
    assert not any({"catalog", "schema"} & set(d) for d in dashboard["datasets"])   # the bundle sets them
    history, results = config.TRIAGE_HISTORY_TABLE, config.INFERENCE_TABLE
    payloads = {config.payload_table_name(m) for m in (config.ARR_MODEL_NAME, config.AFIB_MODEL_NAME)}
    assert payloads == {"bio_ecg12_arr_payload", "bio_ecg12_afib_payload"}
    for name, query in sql.items():
        tables = set(re.findall(r"\b(?:FROM|JOIN)\s+([\w.`]+)", query))
        tables.discard("(SELECT")
        assert tables and all("." not in t for t in tables), (name, tables)      # bare names only
        assert not re.search(r"_\d{8}\b", query), name                         # no per-date table
        # Batch tiles read only the batch tables; live tiles only the endpoints' payload tables.
        assert tables <= ({history, results} if name in batch else payloads), (name, tables)
    latest = f"batch_date = (SELECT max(batch_date) FROM {history})"
    for name in batch - {"trend"}:
        assert latest in sql[name], name                                         # single-day tiles: latest day
    assert latest not in sql["trend"] and results in sql["trend"]                # the trend: every day
    assert "acquisition_datetime_utc" in sql["arrivals"] and "mrn" in sql["worklist"]
    for table in payloads:
        assert table in sql["live_requests"] and table in sql["live_predictions"] and table in sql["live_warmups"]
    # The app's warm-up pings: left out of every live tile (NULL client_request_id kept), counted apart.
    not_warmup = f"client_request_id IS DISTINCT FROM '{config.WARMUP_REQUEST_ID}'"
    assert sql["live_requests"].count(not_warmup) == sql["live_predictions"].count(not_warmup) == 2
    assert sql["live_warmups"].count(f"client_request_id = '{config.WARMUP_REQUEST_ID}'") == 2
    assert not_warmup not in sql["live_warmups"]
    # Only the response JSON is parsed; the request JSON (the ECG) is only measured.
    assert "from_json(request" not in sql["live_requests"] + sql["live_predictions"]
    assert "length(request)" in sql["live_requests"]
    assert "from_json(response, 'predictions ARRAY<STRUCT<arr_prob: DOUBLE" in sql["live_predictions"]
    assert "from_json(response, 'predictions ARRAY<ARRAY<DOUBLE>>')" in sql["live_predictions"]

    page = dashboard["pages"][0]
    assert page["pageType"] == "PAGE_TYPE_CANVAS" and page["layoutVersion"] == "GRID_V1"
    layout = page["layout"]
    headers = {item["widget"]["name"]: "".join(item["widget"]["multilineTextboxSpec"]["lines"])
               for item in layout if "multilineTextboxSpec" in item["widget"]}
    assert headers["hdr-batch"].startswith("### Batch monitoring") and "endpoints not called" in headers["hdr-batch"]
    assert headers["hdr-live"].startswith("### Live serving") and "_payload" in headers["hdr-live"]
    # The no-data limitation is stated on the dashboard itself.
    assert "until the DAILY job has run once" in headers["hdr-batch"]
    assert "until AI Gateway has delivered the first inference-table logs" in headers["hdr-live"]
    widgets = {item["widget"]["name"]: item for item in layout}
    assert {"triage-bar", "afib-age-bar", "worklist-table", "arrivals-bar", "live-volume", "live-exec",
            "live-arr-prob", "live-afib-prob", "live-table", "kpi-warmups"} <= set(widgets)
    # Every batch widget sits above the live header, every live widget below it.
    live_y = widgets["hdr-live"]["position"]["y"]
    for name, item in widgets.items():
        datasets = {q["query"]["datasetName"] for q in item["widget"].get("queries", [])}
        if datasets:
            assert (item["position"]["y"] > live_y) == bool(datasets & live), name

    rows = {}
    for item in layout:                                                          # 12-column rows, no gaps
        rows[item["position"]["y"]] = rows.get(item["position"]["y"], 0) + item["position"]["width"]
    assert set(rows.values()) == {12}
    datasets_used = set()
    for item in layout:                                                          # field bindings match
        widget = item["widget"]
        if "spec" not in widget:
            continue
        names = {f["name"] for q in widget["queries"] for f in q["query"]["fields"]}
        datasets_used |= {q["query"]["datasetName"] for q in widget["queries"]}
        used = set()
        for key, enc in widget["spec"]["encodings"].items():
            if key == "columns":
                used |= {c["fieldName"] for c in enc}
                continue
            if "fieldName" in enc:
                used.add(enc["fieldName"])
            used |= {f["fieldName"] for f in enc.get("fields", [])}
        assert used <= names, (widget["name"], used - names)
        version = {"counter": 2, "table": 2, "bar": 3, "line": 3}[widget["spec"]["widgetType"]]
        assert widget["spec"]["version"] == version, widget["name"]
    assert datasets_used == set(sql)                                             # no orphan datasets
