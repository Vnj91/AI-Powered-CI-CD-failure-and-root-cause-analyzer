# CI/CD Root Cause Analyzer — Complete Project Context

> Paste this file into ChatGPT as project context. It describes the implementation, not a proposed redesign.

## 1. Instruction for ChatGPT

Act as a senior Python, DevOps, MLOps, security, and Streamlit engineer for this repository.

- Preserve existing behavior unless I explicitly request a change.
- Treat `main` as the current source of truth.
- Work only with repository facts in this document and files I provide later.
- Prefer the smallest correct change and add/update tests.
- Do not invent credentials, GitHub API behavior, model artifacts, or deployment infrastructure.
- Keep secrets redacted and never recommend logging raw tokens or logs.
- The deterministic RCA path must remain usable without AWS, Tavily, Ollama, or a GitHub token.
- Do not introduce outcome leakage into prediction features or training.
- Do not make prediction a CI release gate; it is advisory.
- Preserve Python 3.11, the existing Pydantic models, Streamlit UI, one-process CSV locking assumptions, and Docker single-replica constraints unless I explicitly request migration.
- Before editing, explain the affected files and validation plan when changes are non-trivial.

## 2. Product summary

The repository implements **CI Signal / CI/CD Root Cause Analyzer**, an operations console that combines:

1. **Pre-CI failure-risk prediction** using genuine GitHub Actions history and commit/file metadata.
2. **Deterministic root-cause analysis** for pasted, uploaded, or GitHub-fetched CI logs.
3. **Optional AI enrichment** with AWS Bedrock or Ollama.
4. **Optional Tavily web research**.
5. **Prediction feedback** that records real CI outcomes and enables retraining.
6. **Deployment tooling** for local Python, Docker, Docker Compose, GHCR, and a release bundle.

The main product loop is:

```text
application change
  -> collect commit/file metadata
  -> estimate failure probability before CI completes
  -> run real CI
  -> if failed, analyze logs and likely culprit commit
  -> record actual outcome
  -> retrain from genuine chronological history
```

Offline deterministic RCA requires no credentials. Public GitHub metadata is available anonymously. Private repositories and Actions log archives require a fine-grained token. AI enrichment is disabled by default.

## 3. Repository layout

```text
app.py                         Streamlit dashboard
config.py                      Central environment/path/security configuration
pyproject.toml                 Ruff and pytest configuration
requirements.txt               Pinned Python dependencies
Dockerfile                     Non-root Python 3.11 Streamlit image
compose.yaml                   Hardened single-container deployment
.env.example                   Optional environment template
.streamlit/config.toml         Streamlit server settings

src/
  constants.py                 Shared failure classifications
  main.py                      GitHub-backed RCA CLI entry point

  agents/
    triage_agent.py           AI/LLM triage schema and implementation
    research_agent.py         Repository/context and Tavily research agent
    synthesis_agent.py        Synthesis into DebuggingBrief

  analysis/
    local_rca.py              Credential-free deterministic RCA guidance

  graph/
    state.py                  Pydantic workflow state and debugging schemas
    workflow.py               LangGraph supervisor and node orchestration
    visualize.py              Graph visualization utility

  integrations/
    github_automation.py      Large GitHub API automation service

  prediction/
    schemas.py                Pydantic prediction/dataset/history schemas
    feature_extractor.py      One source for training and inference features
    data_collector.py         GitHub history collection and prior-run features
    dataset_validator.py      Leakage, ordering, balance, and quality checks
    trainer.py                Random Forest and optional category training
    predictor.py              Model loading and inference
    evaluator.py              Binary/multiclass metrics
    service.py                High-level prediction/history orchestration
    history_store.py          In-process locked prediction-history persistence
    feedback.py               Outcome/accuracy feedback service
    category_mapper.py        Stable failure-category taxonomy and mappings
    gha_actions.py            GitHub Actions predict/feedback commands
    cli.py                    Collect/inspect/train/evaluate/predict/feedback CLI
    scenario_planner.py       Real CI scenario planning
    training_data_generator.py GitHub CLI generation/resume/cleanup workflow

  tools/
    log_parser.py             ANSI/timestamp cleanup and structured log parsing
    commit_analyzer.py        Evidence-based culprit commit ranking
    code_context.py           Bounded repository source context
    github_loader.py          Legacy GitHub log loader
    tavily_search.py          Optional Tavily search wrapper

  utils/
    llm.py                    Provider-neutral Bedrock/Ollama/no-LLM boundary
    redaction.py              Best-effort secret redaction
    shared_utils.py           JSON, output, duration, and validation helpers

  prompts/
    prompts.py                Prompt templates for triage/research/synthesis

scripts/
  run_local.sh               Python 3.11 setup and Streamlit launcher/check
  generate_training_data.py  Training-run generator entry point
  generate_prediction_runs.py Prediction scenario generator

data/
  historical_runs.csv        Genuine collected workflow history
  prediction_history.csv     Stored pre-CI predictions and actual outcomes
  prediction_history_download.csv  Download/sync copy
  generated_runs.json        Metadata for generated real runs; not fabricated training data
  generated_run_plan.json    Planned real-run scenarios
  prediction_run_marker.txt  Generator marker

models/
  failure_predictor.joblib
  failure_predictor_metadata.json
  failure_category_predictor.joblib
  failure_category_predictor_metadata.json

output/                        Generated report directory
docs/DEPLOYMENT.md             Deployment and security guide
.github/workflows/             CI, model training, feedback, and controlled failure workflows
 tests/                         Pytest suite
```

## 4. Technology stack

- Python 3.11+
- Streamlit 1.62
- Pydantic 2.13
- LangGraph 1.2 / LangChain 1.3
- PyGithub 2.10
- pandas 3.0 / NumPy 2.4 / scikit-learn 1.9 / joblib 1.5
- boto3 and LangChain AWS for Bedrock
- LangChain Ollama for local Ollama
- Tavily Python for optional web research
- pytest 9.1
- Docker and Docker Compose
- GitHub Actions and GHCR
- Ruff for lint

## 5. Configuration contract

All settings are centralized in `config.py` and loaded from `.env` plus process environment.

Important paths:

- `DATA_DIR` default: `PROJECT_ROOT/data`
- `MODELS_DIR` default: `PROJECT_ROOT/models`
- `OUTPUT_DIR` default: `PROJECT_ROOT/output`
- Historical dataset: `data/historical_runs.csv`
- Prediction history: `data/prediction_history.csv`
- Binary model: `models/failure_predictor.joblib`
- Binary metadata: `models/failure_predictor_metadata.json`
- Category model: `models/failure_category_predictor.joblib`
- Category metadata: `models/failure_category_predictor_metadata.json`

Important variables:

- `GITHUB_ACCESS_TOKEN`: fine-grained Actions-log/private-repository token
- `LLM_PROVIDER`: `none`, `auto`, `bedrock`, or `ollama`
- `BEDROCK_MODEL_ID`, `AWS_REGION`, normal AWS credential chain
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_REQUEST_TIMEOUT_SECONDS`
- `TAVILY_API_KEY`: optional web research only
- `APP_PASSWORD`: shared dashboard password; session-only authentication
- `ALLOWED_REPOSITORIES`: comma-separated exact repository allowlist
- `DEFAULT_REPOSITORY`: initial dashboard repository
- `ANALYSIS_COOLDOWN_SECONDS`: default 5
- `MAX_LOG_UPLOAD_BYTES`: default 2 MiB
- `DATA_DIR`, `MODELS_DIR`, `OUTPUT_DIR`: runtime path overrides

Repository access:

- An empty allowlist permits every syntactically valid `owner/repository`.
- Allowlisting is case-insensitive and exact.
- Set `APP_PASSWORD` and `ALLOWED_REPOSITORIES` before public exposure.
- Dashboard tokens are session state only and are not persisted.

Provider behavior:

- `none`: do not construct an LLM client; deterministic path remains available.
- `bedrock`: requires detectable AWS identity and model access.
- `ollama`: assumes the configured endpoint/server/model; readiness is checked during use.
- `auto`: AWS identity first, explicitly configured Ollama second, otherwise no LLM.

## 6. Major Pydantic and runtime schemas

### WorkflowRunRecord

Repository, workflow name/id, run ID/number, branch, commit SHA, timestamp, status, conclusion, duration, event, actor, commit message, change counts, changed-file JSON, extension JSON, file-category flags, previous status, rolling failure fields, `actual_failure`, and `actual_category`.

### FailurePrediction

`model_available`, optional probability, predicted failure boolean, LOW/MEDIUM/HIGH/UNKNOWN risk level, predicted category, category confidence, top risk factors, full feature list, model version, and warnings.

### PredictionHistoryRecord

UUID prediction ID, timestamp, repository, workflow, run ID, commit SHA, probability, predicted outcome/category, actual outcome/category/conclusion, feedback timestamp, and model version.

### DebuggingBrief

Title, generated timestamp, repository/run ID, error type/message/category/severity, root-cause summaries, affected files/components, prioritized fix suggestions, relevant links, research summary, overall confidence, duration, and evidence-ranked culprit commit details.

Fix suggestions contain priority, title, description, implementation steps, optional code example, confidence, and source.

### Log parser models

`StackFrame` and `ParsedError` contain exception type/message, category, failed step, exit code, stack trace, parsed frames, relevant lines, and raw error block. `LogParseResult` contains success, list of errors, primary error, line count, error count, and summary.

Log parser categories are dependency, syntax, test_failure, configuration, build, runtime, network, permission, timeout, unknown, and lint.

The stable product failure taxonomy is dependency, test, build, lint, docker, kubernetes, infrastructure, configuration, secrets, deployment, network, permissions, and unknown.

### Workflow state

`GraphState` contains repository, raw log, log path, workflow run ID, parse result, primary error, triage result, research result, debugging brief, workflow phase, next action, retry counts, messages, error message, and timestamps.

Workflow phases: initialized, ingesting, parsing, triaging, researching, synthesizing, completed, and failed.

## 7. Core data flows

### A. Offline pasted/uploaded log analysis

```text
text upload/paste
  -> bound to MAX_LOG_UPLOAD_BYTES
  -> parse_log_content()
  -> remove ANSI and timestamps
  -> extract common Python/npm/pip/pytest/generic/GitHub/exit-code evidence
  -> choose primary error
  -> map category
  -> build_local_debugging_brief()
  -> Markdown/JSON-style UI rendering
```

No external API is called. The default log upload limit is 2 MiB, but may be configured.

### B. GitHub live repository analysis

```text
owner/repository
  -> validate syntax and allowlist
  -> session/environment token
  -> verify repository/account status
  -> discover workflow definitions
  -> select workflow
  -> get newest failed run, not merely newest run
  -> get jobs/steps and bounded log archive
  -> in-memory text combination
  -> redact secret formats
  -> deterministic local brief OR optional LangGraph enrichment
```

GitHub public metadata can be anonymous. Actions log downloads require a repository Actions/log token. An authenticated account can also list repositories.

### C. Pre-CI prediction

```text
real commit SHA
  -> get commit metadata and changed files
  -> collect only prior completed runs
  -> derive historical branch/workflow features
  -> materialize feature row through FailureFeatureExtractor
  -> load trusted Random Forest artifact
  -> predict probability/category
  -> store prediction if workflow is still pending
  -> later merge actual conclusion through feedback
```

Pull request prediction uses the real PR head SHA instead of GitHub's synthetic merge SHA.

### D. Feedback loop

```text
completed CI run
  -> run-linked prediction snapshot
  -> merge with latest finalized prediction history
  -> match run ID first
  -> fallback exact or unambiguous commit SHA
  -> map conclusion to success/failure/cancelled
  -> update one history row
  -> export prediction-history artifact
```

Cancelled, skipped, neutral, stale, and unknown conclusions are not silently converted to success.

### E. Training

```text
real historical CSV
  -> validate 20+ rows, timestamps, binary labels, duplicate IDs, chronology
  -> sort by timestamp/run ID
  -> materialize exact model features
  -> chronological 80/20 holdout with both classes in each side
  -> median imputation + 300-tree balanced Random Forest
  -> atomic model and metrics output
  -> optional category model from labeled failures
  -> publish artifacts
```

Target/metadata columns are never included: `actual_failure`, `actual_category`, `status`, `conclusion`, and `duration_seconds`.

## 8. Feature columns and model behavior

Core numeric features:

- `files_changed`
- `lines_added`
- `lines_deleted`
- `number_of_commits`
- `dependency_files_changed`
- `ci_workflow_files_changed`
- `docker_files_changed`
- `test_files_changed`
- `infrastructure_files_changed`
- previous-run status success/failure/other flags
- `previous_failure_count`
- `recent_failure_count`
- `recent_failure_rate`
- failures in the same workflow
- failures on the same branch
- `similar_previous_failures`
- `changed_extension_diversity`

Plus changed-file counts for:

- `py`, `yml`, `yaml`, `json`, `tf`, `hcl`, `dockerfile`, `sh`, `md`, `js`, `ts`, `java`, `xml`, `other`

Feature parity is enforced by materializing training data through the same extractor used for live inference.

Binary risk bands:

- `< 45%`: LOW
- `45%–74.99%`: MEDIUM
- `>= 75%`: HIGH
- No usable model: UNKNOWN

The failure/predict threshold is 50%. High risk never blocks CI or deployments.

## 9. Dataset schemas

### historical_runs.csv

```text
repository, workflow_name, workflow_id, run_id, run_number, branch,
commit_sha, timestamp, status, conclusion, duration_seconds, event, actor,
commit_message, files_changed, lines_added, lines_deleted, number_of_commits,
changed_files_json, changed_extensions_json, dependency_files_changed,
ci_workflow_files_changed, docker_files_changed, test_files_changed,
infrastructure_files_changed, previous_run_status, previous_failure_count,
recent_failure_count, recent_failure_rate, previous_failures_same_workflow,
previous_failures_same_branch, similar_previous_failures, actual_failure,
actual_category
```

### prediction_history.csv

```text
prediction_id, timestamp, repository, workflow, run_id, commit_sha,
failure_probability, predicted_failure, predicted_category, actual_failure,
actual_category, actual_conclusion, feedback_recorded_at, model_version
```

The download file may have the same columns in a slightly different physical order. Only real predictions are stored; unavailable-model attempts and manual scenario scores are excluded from feedback history.

## 10. Streamlit dashboard

The application exposes seven tabs:

1. **Automation** — GitHub connection, session token, workflow discovery, commit/run snapshots, live failed-run analysis, history synchronization.
2. **Overview** — readiness, dataset/model/feedback metrics, capability table, loop summary.
3. **Analytics** — real workflow trends, failure category breakdown, change-risk bands, prediction accuracy trends, honest empty states.
4. **Failure analysis** — pasted/uploaded local analysis or GitHub automatic/AI-enriched analysis.
5. **Risk lab** — manual snapshot scoring or exact GitHub commit prediction.
6. **Data & model** — inspect/upload/collect/train/evaluate artifacts.
7. **Feedback** — verified outcome counts, accuracy, history preview/download.

Safety behavior:

- Shared-password gate with constant-time string comparison.
- Exact repository allowlist.
- Session-only GitHub token.
- Cooldown on external operations.
- Safe exception text redaction and bounded UI inputs.
- One-process cache invalidated by model file modification signatures.
- Atomic CSV/joblib/JSON writes.
- No background polling.
- No cross-process coordination beyond the documented single replica.

## 11. GitHub integration details

`GitHubAutomationService` contains safe Pydantic snapshots for:

- connection status
- repository summary
- changed files and commit snapshots
- workflow summaries
- workflow runs
- jobs and steps
- log files/bundles
- prediction input and prediction result
- failed-run context
- complete automation snapshots

Log download safety:

- Maximum compressed archive size: 2 MiB default (may be configured)
- Maximum decoded combined log size: 2 MiB default
- Maximum individual text size: 2 MiB
- Maximum log files/jobs and text preview bounds
- ZIP size limits and per-entry limits
- no raw logs in GraphState or GitHub response models
- best-effort secret regex redaction

GitHub calls that cannot proceed because of missing token/permission return actionable authentication errors rather than exposing credentials.

## 12. Deterministic RCA and AI enrichment

The parser has bounded fallthrough order:

1. GitHub `##[error]` and exit-code evidence
2. Python exceptions and traceback stack frames
3. npm/Node module errors
4. pip resolution/install errors
5. pytest failure summaries and bare assertions
6. generic error lines
7. GitHub error markers
8. exit-code-only fallback

No parser match creates a conservative unknown/error brief, not a fabricated diagnosis.

Redaction targets private keys, GitHub/AWS/JWT tokens, authorization headers, password/secret/token/API-key assignments, and URL credentials.

AI enrichment workflow:

```text
supervisor -> ingest -> parse -> triage -> research -> synthesize -> finish
```

Routing is deterministic. Maximum graph retries are three per failed step. The final synthesis includes culprit evidence and an AI or deterministic source label.

The research agent fetches bounded code context and can use optional Tavily. The culprit analyzer ranks commits based on stack/frame file overlap, change categories, dependency/workflow/Docker/test/infra evidence, failure category, and failed-step keywords. It is not causal proof.

## 13. GitHub Actions automation

### CI/CD Pipeline

Triggers on pushes and pull requests to `main`, plus manual dispatch.

Major jobs:

1. Pre-CI failure prediction
2. Ruff lint
3. Python compileall
4. Unit tests with coverage
5. Prediction/provider-focused tests
6. Import/build validation
7. pip-audit dependency security scan
8. Docker build and health validation
9. GHCR publish on successful `main` push
10. Downloadable deployment release bundle on successful `main` push

CI sets `LLM_PROVIDER=none`, tests providers through mocks, and does not make external AI calls.

Pull request prediction uses `pull_request.head.sha`. Prediction is advisory and never gates CI/release.

### Train Failure Predictor

Triggered by workflow dispatch, weekly schedule, or completed CI/failure-generator workflows on `main`.

- Collects up to 500 real runs.
- Validates genuine data.
- Trains only if quality gate passes.
- Evaluates and uploads model/dataset/reports artifacts.
- Uses the repository as default if no input repository is supplied.

### Prediction Feedback

Triggered after the main CI workflow completes.

- Downloads the run-scoped prediction snapshot.
- Downloads the latest finalized history artifact.
- Serializes merge with prediction-history concurrency.
- Records outcome against the matching run/commit.
- Uploads the new finalized history artifact.

### Controlled CI Failure Generator

A manual development-only workflow that deliberately triggers lint, test, build, dependency, or Docker failures.

- It never directly edits `historical_runs.csv`.
- Generated scenarios must later be collected as real GitHub history.
- It is excluded from normal product model automation when possible.

## 14. Docker and deployment

The Docker image:

- Uses `python:3.11-slim`
- Installs build-essential and curl
- Creates a non-root `appuser`
- Copies application code
- Makes `data`, `models`, and `output` writable
- Runs Streamlit on port 8501
- Runs health checks against `/_stcore/health`
- Defaults to binding `0.0.0.0`

Compose:

- Runs exactly one `dashboard` container
- Uses named volumes for `data`, `models`, and `output`
- Sets a read-only root filesystem
- Uses tmpfs for `/tmp`
- Drops Linux capabilities
- Disables privilege escalation
- Adds `host.docker.internal`
- Restarts unless stopped
- Publishes `APP_HOST_PORT` or 8501

Runtime state should persist separately in named volumes. Do not run multiple replicas against the same volume because no cross-process lock or database coordinates history writes.

External deployment requires:

1. One replica with WebSocket support
2. Writable `/home/appuser/app/data`, `/models`, and `/output`
3. Runtime secrets, never baked into images
4. Optional workload identity instead of static AWS keys
5. `APP_PASSWORD` and exact allowlist for public exposure
6. HTTPS/TLS and an appropriate reverse proxy, VPN, or access policy
7. Health probe on `/_stcore/health`

A health probe proves only that Streamlit is alive. Each capability has separate readiness: GitHub log access, model artifact, AWS identity/model access, Ollama endpoint/model, and Tavily key.

## 15. Local and test commands

### Local dashboard

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
streamlit run app.py
```

Open `http://127.0.0.1:8501`.

Repository launcher:

```bash
./scripts/run_local.sh
./scripts/run_local.sh --check
```

The launcher defaults to `.venv311`, port 8501, and Python 3.11.

### Docker

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
curl -fsS http://127.0.0.1:8501/_stcore/health
```

### Tests and lint

```bash
pytest -q
ruff check .
python -m compileall -q app.py config.py src tests
```

### Prediction CLI

```bash
python -m src.prediction.cli collect owner/repository --output data/historical_runs.csv --limit 500
python -m src.prediction.cli inspect --dataset data/historical_runs.csv
python -m src.prediction.cli train --dataset data/historical_runs.csv --model models/failure_predictor.joblib
python -m src.prediction.cli evaluate --dataset data/historical_runs.csv --model models/failure_predictor.joblib
python -m src.prediction.cli predict owner/repository <commit-sha> --branch main --workflow "CI/CD Pipeline"
python -m src.prediction.cli feedback owner/repository <commit-sha> --conclusion failure --run-id 123
```

### RCA CLI

```bash
python -m src.main owner/repository --output output
```

This uses the configured GitHub token and provider settings. It writes `debugging_brief.md` and `debugging_brief.json` to the output directory.

### Training-data generator

```bash
python3 scripts/generate_training_data.py --check-env
python3 scripts/generate_training_data.py --runs 30 --success-runs 15 --failure-runs 15 --dry-run
python3 scripts/generate_training_data.py --runs 2 --success-runs 1 --failure-runs 1 --execute
```

Live generation requires authenticated GitHub CLI, a clean working directory, Git identity, and uses real workflows; it must not be assumed to be a unit-test-only operation.

## 16. Test coverage areas

The `tests/` suite covers:

- Atomic/idempotent CSV collection and duplicate removal
- Collector filtering and definitive binary outcomes
- Feature parity and missing value handling
- Temporal sorting and temporal split quality
- Binary and category training/prediction
- Corrupt/missing model behavior
- Probability and risk bounds
- Prediction history append/update/concurrency
- Feedback run-ID and commit matching
- Ambiguous abbreviated SHAs
- GHA predict/feedback helper behavior
- Category mapping taxonomy and conclusion mapping
- Leakage and dataset validation
- Pytest, ANSI, pip, exit-code, and parser handling
- Local/offline RCA guidance and Markdown export
- Redaction patterns and length limits
- Latest failed run versus newer successful run
- Culprit commit evidence and run-ID association
- Graph retries and terminal failed state
- Provider status and Bedrock/Ollama/no-LLM behavior
- Streamlit dashboard cold start, password gate, repository allowlist, tabs, local analysis, GitHub token session state, live RCA, history sync, data upload, training, and analytics
- Generated-run planning, cleanup, resume, rate limits, and branch restoration
- Workflow and Docker/release assumptions
- Controlled intentional-failure test behavior
- Log truncation preserving tail content

## 17. Known architectural constraints and non-goals

- The system is not a distributed prediction service.
- It has no database, REST API, authentication server, queue, or multi-tenant isolation.
- Streamlit session state is not a durable control plane.
- In-process locks do not coordinate multiple containers or replicas.
- Prediction history and model artifacts are local files or immutable GitHub artifacts.
- The model is advisory and should not be a release gate.
- Feature importance is associated with model behavior, not proven causal impact.
- Culprit ranking is evidence-based and explicitly not definitive causality.
- Uploaded/pasted logs are bounded but could still contain personal or operational data; output should be retained redacted and with an appropriate policy.
- Secret redaction is best-effort. It is not a substitute for not logging secrets.
- Tavily research is optional and can be unavailable without breaking core RCA.
- Public GitHub API access is subject to anonymous rate limits.
- Compose named volumes and model installation are manual trust boundaries.
- Local generated-run data is metadata for real workflow runs, not synthetic training truth.
- The Docker image contains source and configuration but intentionally not trained models or live runtime CSV history.

## 18. Security and operational rules

- Never bake AWS or GitHub credentials into Docker images or source.
- Prefer workload identities and fine-grained repository tokens.
- Scope GitHub tokens to repository contents and Actions/log reads only.
- Set both `APP_PASSWORD` and `ALLOWED_REPOSITORIES` on public deployments.
- Redact all external logs and exception messages.
- Do not echo environment variables or credential values.
- Trust only model/joblib artifacts produced by the repository training workflow.
- Use immutable `sha-<12 chars>` GHCR tags for deployments when possible.
- Back up `data`, `models`, and `output` volumes securely.
- Keep exactly one dashboard replica.
- Place public deployments behind TLS and an identity-aware proxy, VPN, or ingress policy.
- Validate every file and repository input.
- Preserve atomic replacement of runtime artifacts.
- Do not use `docker compose down --volumes` unless runtime data may be permanently deleted.

## 19. Common troubleshooting

- **Dashboard opens but prediction is unavailable:** no trusted model artifact or corrupt joblib file.
- **Logs require a token:** public metadata may work, but private repos and Actions archive access need Actions/log read scope.
- **Latest failed run result is wrong:** verify workflow selection and allowlist; the automation finds the newest failed run regardless of a newer success.
- **Training refuses data:** require 20 real runs, binary labels, valid timestamps, no duplicate run IDs, and both outcomes.
- **Category model missing:** category training needs 10+ failed labeled categories and a valid temporal split.
- **AI enrichment disabled:** provider is none/no provider ready; AI status is separate from Streamlit health.
- **Docker Ollama unreachable:** from Compose use `host.docker.internal`, not `127.0.0.1` inside the container.
- **Prediction history missing:** restore/download the feedback workflow artifact or synchronize via the dashboard.
- **App password not set:** dashboard access gate is intentionally disabled.
- **Allowlist empty:** all valid repository names are allowed.
- **Container write failure:** volumes and directories must remain writable to `appuser`.
- **Health check passes but GitHub fails:** health is liveness only, not readiness for integrations.

## 20. Existing documentation and source anchors

Read these first when additional repository detail is needed:

- `README.md` — overview, quick start, architecture, model safety, and training generation
- `explanation.md` — detailed implemented feature/architecture/flow guide
- `docs/DEPLOYMENT.md` — runtime, credentials, Docker, Compose, GHCR, hosting, and validation
- `REPORT_SUMMARY.md` — project/report summary
- `app.py` — dashboard behavior and UI state
- `config.py` — configuration contract
- `src/prediction/` — model/data feedback implementation
- `src/analysis/local_rca.py` — credential-free RCA guidance
- `src/tools/log_parser.py` — deterministic extraction
- `src/graph/workflow.py` — enrichment workflow
- `src/integrations/github_automation.py` — GitHub API integration
- `.github/workflows/` — CI/release/training/feedback behavior
- `tests/` — executable behavioral specification
