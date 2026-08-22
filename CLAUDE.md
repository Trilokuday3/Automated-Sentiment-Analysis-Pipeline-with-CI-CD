# CLAUDE.md
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is
An end-to-end YouTube-comment sentiment analysis pipeline: a DVC-orchestrated ML pipeline
trains a TF-IDF + LightGBM model, an MLflow-backed Flask API serves predictions and chart/
wordcloud/trend-graph generation from that model, and a Chrome extension frontend calls the
API against a YouTube video's comments.

The codebase has **three parts**:
- `src/` + `dvc.yaml` + `params.yaml` — the ML pipeline (`data_ingestion` → `data_preprocessing`
  → `model_building` → `model_evaluation` → `model_registration`), run via `dvc repro`.
  Produces `lgbm_model.pkl` / `tfidf_vectorizer.pkl` at repo root and registers runs to MLflow.
- `flask_app/` — the **backend**: the Flask API actually served in production (this is what
  `Dockerfile`'s `CMD` runs). Loads `lgbm_model.pkl` / `tfidf_vectorizer.pkl` from repo root at
  import time.
- `yt-chrome-plugin-frontend/` — the **frontend**: a vanilla-JS Chrome extension
  (`manifest.json` / `popup.html` / `popup.js`) that reads the active tab's YouTube video ID,
  fetches its comments, and posts them to the Flask API.

There is also a root-level `app.py` — a near-duplicate of `flask_app/app.py` (older, pre-package-split
copy) that **Docker does not run**. It has already drifted (different port, different model-file
paths) from `flask_app/app.py`. Treat it as dead code; don't edit it under the assumption it's live,
and prefer deleting it over updating it if you touch this area.

## Commands
```powershell
# ML pipeline
dvc repro                     # re-run the full pipeline per dvc.yaml
dvc dag                       # view the pipeline stage graph

# Backend (Flask API)
pip install -r requirements.txt -r requirements-dev.txt
python -m nltk.downloader stopwords wordnet     # required before running app or tests
python flask_app/app.py       # dev server, port 5000
pytest tests/ -v               # all tests
pytest tests/test_app.py -v    # single file
pytest tests/ -v -k "predict"  # by name
flake8 flask_app src tests --max-line-length=127

# Docker (matches what CI/CD builds)
docker build -t sentiment-app .
docker run -p 5000:5000 sentiment-app
```
There is no build step for the frontend — load `yt-chrome-plugin-frontend/` as an unpacked
extension via `chrome://extensions`.

## Architecture notes
- **Backend port**: `flask_app/app.py` binds `0.0.0.0:5000`. The CD job in
  `.github/workflows/cicd.yaml` currently deploys the container with `-p 8080:8080`, which does
  not match — confirm which side you're fixing (app port vs. deploy mapping) before touching either.
- **Model loading**: `flask_app/app.py` loads `./lgbm_model.pkl` and `./tfidf_vectorizer.pkl`
  relative to the process's working directory at import time (module-level, not per-request) —
  keep the working directory assumption in mind if you change how the app is launched (e.g. via
  gunicorn, a different `WORKDIR` in Docker, etc.).
- **MLflow tracking URI** is hardcoded (`http://13.233.120.68:5000/`) in both
  `src/model/model_evaluation.py` and `src/model/register_model.py`. If this ever needs to change,
  update both, or better, factor it into `params.yaml`.
- **Frontend API key**: `yt-chrome-plugin-frontend/popup.js` currently hardcodes a YouTube Data
  API key and a fixed backend `API_URL`. Don't add more secrets this way — flag it rather than
  follow the existing pattern if you're touching this file.
- **CI** (`.github/workflows/cicd.yaml`): `integration` job installs deps, downloads NLTK corpora,
  lints (`flake8`, syntax-error-only gate plus a non-blocking full pass), then `pytest tests/ -v`.
  `build-and-push-ecr-image` and `Continuous-Deployment` only run after `integration` passes and
  push/deploy to AWS (ECR + a self-hosted runner) — treat these as real deploy steps, not sandboxed CI.

## Git Commit Rule
After **every** change (not a judgment call — every time), give commit messages for it,
grouped and formatted exactly like this:
1. State which side each group of changes belongs to as a heading — `Backend` or `Frontend`
   (or `General` for changes that are neither, e.g. cleanup, docs). If both sides changed,
   say which should be committed first and why.
2. Under each heading, one block per logical commit:
   ```
   git add <exact file names, no `-A` or `.`>
   git commit -m "<type>(<scope>): <summary>"
   ```
   Conventional Commits style (`feat`, `fix`, `chore`, `refactor`, `docs`, `test`), message
   explains *why*, not just what.
3. Do **not** append `Co-Authored-By: Claude` (or any Claude/Anthropic attribution).
4. Claude must only *give* these as text — never run `git add`/`git commit` on the user's
   behalf. Committing stays a manual, user-driven action.
If a change is trivial enough that no commit is warranted (exploratory/scratch edits), say so
instead of manufacturing one.
