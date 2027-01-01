# EuroEval

This is a repository for the language model evaluation framework EuroEval, focused on
robust evaluation of language models on European tasks. Can evaluate encoders, base
decoders and instruction tuned decoders. The repo contains both the evaluation
framework, frontend, and leaderboard generation.

## Git workflow

- Create a feature branch before making changes; do not work directly on `main`.
- Commit all intended changes to the feature branch before finishing the task.
- Do not leave staged, unstaged, or untracked task changes on `main`, or leave
  uncommitted task changes on a feature branch. Preserve unrelated user changes.

## Project Overview

### Evaluation Framework

Python package with config in `pyproject.toml` and source code in `src/euroeval`.

### Frontend

Vue.js + Typescript + Vite frontend with configs in the repo root (e.g., `package.json`,
`vite.config.ts`, `tsconfig.json`) and source code in `src/frontend`. Deployment is
handled on Sparkie. Manage all JavaScript packages and scripts with pnpm; do not use
npm, npx, or another package manager. The repository pins pnpm in `package.json` and
commits `pnpm-lock.yaml`. Install with `pnpm install --frozen-lockfile`; run scripts
with `pnpm run <script>` and package binaries with `pnpm exec <command>`.

With explicit production permission, run `make frontend` to publish a verified
static build on Sparkie over SSH. Set `EUROEVAL_USE_PUBLISHED_DATA=1` for a
code-only build without local leaderboard output. See
[ADR 0016](docs/adr/0016-website-compose.md) for deployment and rollback.

### Production API deployment

The Sparkie website, API and Redis are managed by `compose.api.yaml` as one project. Use
`src/scripts/api_compose.py` and the private server-side runtime override, never manual
container recreation. Read the local-deployment section of
`VOLUNTEER_WORKER_OPERATIONS.md` before changing the deployment or advertised worker
release. Preserve the external Redis volume and never run competing Redis writers.
Production changes require explicit user permission.

### Leaderboard Generation

Python package with config in `pyproject.toml` (same as evaluation framework) and source
code in `src/leaderboards`. Leaderboards are CSVs and the evaluation queue is handled
via Github issues.

### Data Flow and Storage

Evaluation results flow through three storage layers:

1. **Hugging Face Bucket** (source of truth):
   - `EuroEval/results`: Tree layout with one JSON file per logical result:
     `results/<sanitise(model_id)>/<dataset>__<split_label>__<shot_label>.json`
   - Identity/filename keyed on `(model_id, dataset, validation_split, few_shot)` —
     distinct results never share a path, so sync is a union (no per-file clobbering)
   - All files contain metadata fields (`commercially_licensed`, `open`,
     `trained_from_scratch`)
   - Synced via `hf sync` command (requires `HF_TOKEN`)

2. **Local `results/` directory** (working copy):
   - Contains the same per-record JSON tree as the HF bucket
   - Git-ignored, synced bidirectionally with HF bucket

3. **`results.tar.gz`** (historical archive):
   - **Location:** `~/pCloud Drive/data/euroeval_backup/results.tar.gz`
   - **Override:** Set `EUROEVAL_RESULTS_BACKUP_DIR` environment variable
   - Contains the `results/` tree (all per-record JSON files)
   - Rebuilt from `results/**/*.json` files on each run
   - 43+ MB, not tracked in git

4. **Backup snapshots** (disaster recovery):
   - **Directory:** `~/pCloud Drive/data/euroeval_backup/`
   - Contains timestamped snapshots: `results_YYYYMMDD_HHMMSS.tar.gz`
   - Rotation: max 10 snapshots or 1 GB total
   - Always preserves at least one backup from a previous day (if any exist)

**Sync direction:** HF bucket → local `results/` → `results.tar.gz` → backup snapshots

The `src/scripts/collect_evaluation_results.py` script orchestrates this flow:

- Downloads new results from HF bucket
- Deduplicates against existing results in `results.tar.gz`
- Rebuilds `results.tar.gz` from the merged results
- Creates timestamped backup before overwrite

### Scripts

There are scripts in `scripts` of various kinds, including generation of leaderboards,
building SEO files, API reference, creating individual datasets, etc. All scripts in
this directory are _persistent_ scripts. One-off scripts don't belong in the repository

- if you need to run a one-off script, store it in /tmp or in-memory.

### Leaderboard and volunteer review

When asked to run `make leaderboards` or `make force-leaderboards`, let its staged
volunteer-review preflight pause before any side effects. For every pending submission,
run `list` and then `show <submission-id>` before forming an opinion. Validate
provenance deterministically: compare like-for-like with canonical public results and
similar models, and check score jumps, repeated patterns, model/image/version/revision
and hardware/speed evidence, counts, scope, canaries, metadata, and warnings. Suspicious
evidence requires rejection with recorded evidence; retain the staged submission for
review. Inconclusive evidence, operational errors, and uncertain partial decisions stay
pending for manual review; never retry an uncertain decision blindly. Clean evidence
supports approval. Explicit user permission is required immediately before each
terminal `approve` or `reject` command, except when the repository-local results tool is
used as described in the volunteer operations guide. Only that tool may make unattended
decisions, and it must follow the same evidence policy. Never deploy to production
unattended.

Run decisions only through the fenced shell commands in
[the volunteer operations guide](VOLUNTEER_WORKER_OPERATIONS.md). Never copy staging
bytes, edit decision markers manually, expose credentials, or delete, overwrite, or
print `.env`; `.env` is the selected local secret store.

### Tests

Python tests are in `tests` and can be run with `make test`. This takes a very long
time, so prefer running tests for the modules you have changed. JavaScript API and script
tests can be run with `pnpm run test:api` and `pnpm run test:scripts`. There are no
frontend component tests.

Only write tests for public functions and classes. Exercise private helpers through
public interfaces; do not import them directly in tests.

Do not add tests for dataset-creation scripts or their conversion helpers. Validate
created datasets through the existing tests in `tests/test_data_loading.py` instead.

## Formatting, linting, and type checking

All checks are run with `make check`, which runs all the pre-commit hooks. The following
tools are used:

- **funcsort** — Python function sorting
- **Ruff** — Python formatter and linter (includes Jupyter notebook support)
- **ty** — Python type checker
- **markdownlint-cli2** — Markdown linting
- **vue-tsc** — TypeScript type checking for the frontend (`src/frontend/`)

The pre-commit hooks also include basic quality checks (end-of-file fixer, trailing
whitespace, debug statements, type annotation enforcement, and notebook stripping).

### Python conventions

- Require a module docstring in every Python module and Google-style docstrings for
  every function and class, including private ones. Include `Args` and `Returns`
  sections whenever relevant.
- Call functions with keyword arguments instead of positional arguments wherever
  possible.
- Never import private functions. If a function must be imported, make it public
  instead of retaining its leading underscore.

### Code Duplication Detection (Slopo)

[Slopo](https://github.com/rafal-qa/slopo) detects semantic code duplicates using
embeddings. Configured in `slopo.conf.yaml` to use local llama.cpp server with Jina
embeddings.

The duplication check runs automatically as part of `make check`. If duplicates are
found, the check **fails**. Review the report in `.slopo/report/index.md` to inspect
duplicate clusters. Not all duplicates need to be fixed:

- **To ignore irrelevant duplicates:** Add their hashes to `.slopo/slopo.ignore.txt`
- **To fix duplicates:** Refactor the flagged code
- **If unsure:** Ask the user whether to proceed with a refactor or ignore the cluster

- **Dataset creation scripts** — Preserve upstream split boundaries when the source
  dataset already has splits. Do not concatenate train/dev/validation/test and
  regenerate new splits unless there is no source split information. Never let source
  training samples end up in validation or test splits. Cap every dataset by capping
  each source split independently at 1,024 train, 256 validation, and 2,048 test
  samples. Add a `-mini` suffix to the Hugging Face repo ID and `DatasetConfig.source`
  only when these caps truncate at least one split.
- **`create_language_spider_plot.py`** — Generate Plotly spider/radial plots comparing
  models across languages. Output is a PNG file (`language-spider-plot.png`). Use when
  asked to create a radial/spider plot for language performance comparison.
  `uv run src/scripts/create_language_spider_plot.py -m MODEL [-l LANGUAGE]`

## Changelog

`CHANGELOG.md` is the release notes for the `euroeval` Python package published to PyPI.
Only add a changelog entry when the change touches the package itself (i.e. files under
`src/euroeval/`).

Do **not** add changelog entries for changes to:

- the frontend (`src/frontend/`)
- the Vercel API endpoints (`api/`)
- scripts (`src/scripts/`)
- tests, CI, build configuration, or documentation
