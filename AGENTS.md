# RealityStream: AI CLI Guide

Active processes for the Google Cloud deployment. Plans and status: [PLAN.md](PLAN.md). Older UI notes: [CLAUDE.md](CLAUDE.md). Webroot rules (secrets, git, styling) still apply: [../AGENTS.md](../AGENTS.md).

## Layout

| Folder | Contents |
|---|---|
| root | `index.html` (loads `about.md`, `projects.md`), docs, and `Procfile`, `requirements.txt`, `.python-version`, `.gcloudignore`, which buildpacks read from the deploy root |
| `api/` | The Cloud Run service: `main.py` (Flask), `run_models.py` (pipeline and CLI), `home.html` (the service's home page), `keystore.py` (local key store, command line) |
| `deploy/` | `deploy-cloud-run.sh`, `add-team-members.sh`, `read-setting.sh`, and `README.md` with the Google Cloud setup steps |
| `js/`, `css/` | Shared front end: `param-input.js`, `model-select.js`, `run-panel.js`, `share-panel.js`, `model-params.js`, `param.css` |
| `models/` | Run Models page (`index.html`), the model list (`README.md`), model subpages, `run-models-colab.py` |
| `parameters/` | Preset YAMLs. Stays put: raw GitHub URLs in `parameter-paths.csv` and the Colab point here |
| `archive/` | Older notebooks and `run_models_archive.py`. Not used by the service |

## Two independent parts

| Part | Files | Ships by |
|---|---|---|
| **Front end** (static) | `index.html`, `models/index.html`, `js/*`, `css/*`, `models/README.md` | Pushing to GitHub (model.earth Pages). Local: http://localhost:8887/realitystream/models/ |
| **API** (Cloud Run service `realitystream`) | `api/*`, `parameters/*.yaml`, `requirements.txt`, `Procfile`, `.python-version` | `./deploy/deploy-cloud-run.sh` |

The front end only sends YAML (the text of `#paramText pre`) to `POST /run`. Anything a page edits must end up in that YAML, and `api/run_models.py` must read it.

`api/home.html` loads the shared JS and CSS from `{{ASSET_BASE}}realitystream/` (https://model.earth/ by default). JS changes reach the Cloud Run home page once they are pushed; a redeploy doesn't carry them.

## API (`api/main.py`)

`GET /` (HTML for browsers, usage JSON otherwise), `GET /health`, `GET /key`, `GET /github-token` (whether GITHUB_REPORTS_TOKEN, or header X-GitHub-Token, can push, cached 5 minutes), `GET /parameters`, `GET /model-params`, `POST /run[?upload=1][&smote=0|1][&stream=1]`, `GET /run/<run_id>` and `POST /share`.

- Run IDs: with `stream=1` (the page sends it), `/run` answers at once with JSON lines: `{"status": "running", "run_id", "report_name"}`, a `{"status": "running", "seconds"}` line every 15 seconds, then the result with `http_status`. The open request keeps Cloud Run's CPU allocated (request-based billing) and the lines keep the connection from idling out. If it drops anyway, `GET /run/<run_id>` returns the result, waiting up to 25 seconds for it so a request stays open (HTTP 202 while running), kept 6 hours in the instance's memory, which `--max-instances 1` makes the only one. Without `stream`, `/run` returns one JSON reply as before.

- Team Passphrase: header `X-API-Key` matching `REALITYSTREAM_API_KEY` (Secret Manager `realitystream-api-key`). With it: 20 runs a day, any models, uploads. Without it: 1 run a day of 1 model. The page's Active mode also limits a run to 2 models (`MODEL_LIMIT` in `js/run-panel.js`); the service doesn't.
- Model settings: the YAML's `split`, `search`, `importance` and `hyperparameters` sections, defined in `api/model-params.yaml` (served at `/model-params`). `run_models.validate_parameters` checks them, and `/run` returns HTTP 400 with `field` before the run is counted. Without the Team Passphrase, any of these sections gets HTTP 403 `key_needed`. A schema default for a field that isn't searched must match `make_model()`; a test checks this.
- Reports: each run writes a `{year}/{name}-{date}T{time}` folder (name: the preset's title from `parameters/parameter-paths.csv` as a slug, such as `eye-blinks-all-six-models`, sent by the page as `?title=`, or `run`) with an `index.html` (localsite's `start/template/report.html`) and a `files.json` listing the folder's files, which the page shows (localsite's `displayCharts()`: PNGs as charts, CSVs as tables). `api/charts.py` writes the PNGs (matplotlib). Models that fail are named with the reason in the folder's README.md and in the reply's `errors`, which the page shows below the results. The local API saves it in the webroot's `reports/` (the reports repo; `REPORTS_DIR` overrides) and returns `output_path`, which the page links after the Run button. On Cloud Run the folder is temporary. With the Team Passphrase and `GITHUB_REPORTS_TOKEN` set, the folder is also pushed to GitHub modelearth/reports, and `github.message` (shown below the Run button) says whether it was, with `github.view_url` (View at) and `github.repo`. A token saved in the browser on the webroot's keys page (`keys/#need=GITHUB_REPORTS_TOKEN`, provider `github-reports`) is sent by the page as header `X-GitHub-Token` on `/run` and `/github-token`, and is pushed with instead of the service's, with or without the Team Passphrase. `GET /` reports `github_token` (true or false, never the value), `reports_repo` and `reports_site`. `models: []` trains no models and still writes the folder.
- Share for review (`js/share-panel.js`, on `models/index.html` only): `POST /share` with JSON `{"run_id", "repo"}` commits that run's report folder to the visitor's fork of modelearth/reports, on its default branch, and returns `view_url` (github.io) and `submit_url` (pull request form). It accepts only forks of modelearth/reports and only the browser's token (`X-GitHub-Token`), never the service's. On Cloud Run the last 10 report folders are kept in memory, up to 6 hours, for this. A browser token that can't write to modelearth/reports isn't sent with runs. Don't add branch creation: reviews happen on the fork's GitHub Pages.
- Daily cost cap `DAILY_COST_LIMIT_USD` (default $0.20). Usage totals in Firestore (collection `usage`), reset at midnight Eastern.
- CORS allows only https://model.earth and local webroots: http on localhost, any `*.localhost` name (such as cloudroot.localhost) and 127.0.0.1, on any port (`LOCAL_ORIGIN`). Add other origins in `ALLOWED_ORIGINS`.
- Live URL: https://realitystream-kwr4qrkopq-uc.a.run.app (also https://realitystream-839376296196.us-central1.run.app), set as `RS_RUN_API` in `js/run-panel.js`.

## Deploy

Setup steps (project creation, billing, auth, Team Passphrase secret, local key store) are in [deploy/README.md](deploy/README.md), shown at model.earth/realitystream/deploy/.

```bash
cd realitystream
./deploy/deploy-cloud-run.sh        # CPU service "realitystream": 4 vCPU, 2 GiB, timeout 3600, max 1 instance
./deploy/deploy-cloud-run.sh gpu    # "realitystream-gpu": NVIDIA L4 (not yet in use, see PLAN.md)
```

- Needs `gcloud auth login`. Settings come from the environment or the env file named in `automation/paths.yaml`, through `deploy/read-setting.sh`: `GOOGLE_PROJECT_ID` (required), `GOOGLE_REGION` (default us-central1), `GOOGLE_TEAM_EMAILS`, `GOOGLE_TEAM_ROLES`. Never print their values.
- The script also runs `deploy/add-team-members.sh` (IAM roles for team emails), downloads the Random Bits Forest binary into `models/random-bits-forest/rbf/`, copies `GITHUB_REPORTS_TOKEN` from the env file to the `github-reports-token` secret when it is missing or differs, and attaches the `realitystream-api-key` and `github-reports-token` secrets when they exist.
- No Dockerfile: buildpacks read `requirements.txt`, `Procfile` and `.python-version`.
- `.gcloudignore` uploads only `api/`, `parameters/`, the buildpack files and the RBF binary. A new file the service reads elsewhere needs a `!` line there. Check with `gcloud meta list-files-for-upload .`
- `--max-instances 1` keeps the run and cost counters exact. Keep it.
- Other settings `api/run_models.py` reads: `GITHUB_REPORTS_TOKEN` (for `upload=1`), `GITHUB_REPORTS_REPO` (owner/name pushed to, default modelearth/reports) and `GITHUB_REPORTS_SITE` (its website for the View at link, default model.earth for modelearth, else `{owner}.github.io/{name}`), `DATACOMMONS_API_KEY` (YAMLs with `dcid`), `ENABLE_GPU`. On Cloud Run, pass them with `--set-env-vars` or `--set-secrets`.
- Logs: `gcloud logging read 'resource.type=cloud_run_revision AND resource.labels.service_name=realitystream' --limit 50 --project "$GOOGLE_PROJECT_ID"`

## Local testing

```bash
cd realitystream
pip install -r requirements.txt
python api/run_models.py parameters/parameters-blinks.yaml   # pipeline only, writes report/
python api/run_models.py --sync-only --report-dir my-folder --repo <useraccount>/reports --remote-dir my-folder   # push a folder to a fork to review at <useraccount>.github.io, no models, no new branches (README.md)
python api/main.py                                    # API on port 8080, usage counted in memory
ASSET_BASE=http://localhost:8887/ python api/main.py  # home page loads your local shared JS (needs a webroot server sending CORS headers)
python -m pytest tests                                # also runs in CI (.github/workflows/tests.yml)
```

On localhost, http://localhost:8887/realitystream/models/ (or http://cloudroot.localhost/realitystream/models/) uses the local API when one answers on port 8080 (`apiBase()` in `js/run-panel.js`), so runs save their reports in your webroot's `reports/` folder. Add `?api=https://realitystream-kwr4qrkopq-uc.a.run.app/` to use Cloud Run instead (`?api=` works only on localhost). The Common Parameters panel (`js/model-params.js`) appears only when that API serves `/model-params`.

## Related repos

- **cloud**: the older Papermill notebook-executor (`cloud/run/app.py`, port 8100, `start cloud`). Not part of this deploy. Its `cloud/run/index.html` loads `realitystream/js/param-input.js` in the `cloud-run` mode.
- **profile**: `profile/item/index.html` also loads `js/param-input.js` and `css/param.css` from here.
