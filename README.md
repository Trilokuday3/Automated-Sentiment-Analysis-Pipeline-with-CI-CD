# YouTube Sentiment Insights

**YouTube Sentiment Insights** is a full-stack, production-minded sentiment analysis platform for YouTube comments: a DVC-orchestrated ML pipeline trains a TF-IDF + LightGBM classifier, an MLflow-backed Flask API serves predictions and visualizations, and a Chrome extension puts it in front of a real user with a single click.

Beyond the ML itself, the project is built as an end-to-end MLOps case study: a reproducible, quality-gated training pipeline; a CI/CD pipeline with commit-SHA image tagging, post-deploy health checks, and automatic rollback; structured observability; and API-key-gated access.

## Highlights

*   **Quality-gated model promotion** — a model is only registered and promoted to MLflow's `Production` stage if it clears a minimum-accuracy gate (`params.yaml`); a regression never reaches the registry.
*   **DVC-tracked metrics & plots** — `dvc metrics diff` / `dvc plots diff` surface model-quality changes (including a rendered confusion matrix) directly from git history, no MLflow UI required.
*   **Zero-downtime-oriented deploys** — every deploy is tagged by commit SHA, health-checked against `/health` before `latest` moves, and automatically rolled back to the previous image on a failed health check.
*   **Separated pipeline-reproducibility CI** — a dedicated, path-triggered GitHub Actions workflow verifies the DVC pipeline still reproduces end-to-end, isolated from the build/deploy pipeline so it can never accidentally promote a model to production.
*   **Structured JSON logging** — every API request logs one JSON line (request id, route, status, latency), ready for CloudWatch/any log aggregator.
*   **Optional API-key auth** — the backend can require a shared `X-API-Key` header (constant-time comparison via `hmac`), toggled purely by environment variable with zero code changes.

## Key Features

*   **On-Demand Sentiment Analysis**: Analyze comments from any YouTube video with a single click.
*   **Comprehensive Visualizations**:
    *   **Sentiment Pie Chart**: Get a quick overview of the sentiment distribution (Positive, Neutral, Negative).
    *   **Sentiment Trend Graph**: Track how audience sentiment evolves over time from the video's publication date.
    *   **Word Cloud**: Instantly identify the most frequently discussed topics and keywords in the comments.
*   **Detailed Comment Metrics**: View a summary of key statistics, including total comments analyzed, number of unique commenters, and average sentiment score.
*   **Top Comments**: See a list of the top 25 most relevant comments along with their predicted sentiment.
*   **Intuitive Chrome Extension**: A simple browser extension serves as the UI, with a Settings page for your YouTube Data API key, backend URL, and (optional) backend API key.

## System Architecture

The application consists of three main components that work together:

1.  **Chrome Extension (Frontend)**: The user-facing part of the application (Manifest V3). When a user is on a YouTube video page and clicks the extension icon, it scrapes the video ID, fetches comments using the YouTube Data API, and sends them to the backend for analysis. It then receives the results and displays them in a structured, visual format.

2.  **Flask API (Backend)**: A Python backend powered by Flask. It exposes several API endpoints to handle requests from the frontend. Its core responsibilities include:
    *   Authenticating requests (optional API-key check) and rate-limiting them.
    *   Preprocessing the raw comment text.
    *   Predicting sentiment using a pre-trained LightGBM model (loaded from a local pickle, or from the MLflow Model Registry's `Production` stage).
    *   Generating all visualizations (pie chart, trend graph, word cloud) on the fly.
    *   Emitting structured JSON logs for every request.

3.  **YouTube Data API**: The official Google API used to fetch video comments reliably.

The end-to-end workflow is as follows:
`User activates Chrome Extension -> Extension calls YouTube API for comments -> Extension sends comments to Flask Backend (with API key, if configured) -> Backend performs analysis & generates visualizations -> Extension displays results to the user.`

## Technology Stack

### Backend & Machine Learning
*   **Python 3.11**
*   **Flask**: For the web API, with **Flask-Limiter** (rate limiting) and **Flask-CORS**.
*   **Scikit-learn**: For TF-IDF vectorization and ML pipelines.
*   **LightGBM**: For the sentiment classification model.
*   **Pandas**: For data manipulation.
*   **NLTK**: For natural language processing tasks (stopwords, lemmatization).
*   **DVC (Data Version Control)**: To create and manage the machine learning pipeline, plus track evaluation metrics/plots.
*   **MLflow**: Experiment tracking and model registry, including automatic `Production`-stage promotion.
*   **Matplotlib, Seaborn & WordCloud**: For generating visualizations.
*   **Gunicorn**: As a production-ready WSGI server.

### Frontend
*   **JavaScript (ES6)**
*   **HTML5 & CSS3**
*   **Chrome Extension API (Manifest V3)**, with runtime-requested host permissions for user-supplied backend URLs.

### Infrastructure & CI/CD
*   **Docker**: For containerizing the Flask application.
*   **AWS (ECR + a self-hosted deploy runner)**: The deployment target for the backend service.
*   **GitHub Actions**: Two workflows — `cicd.yaml` (build/test/deploy on every push) and `pipeline-validation.yaml` (DVC pipeline reproducibility, triggered only when pipeline-relevant files change).

## Machine Learning Pipeline

This project uses a DVC-powered pipeline to ensure reproducibility and modularity in the machine learning workflow:

1.  **Data Ingestion**: Loads the raw dataset of YouTube comments.
2.  **Data Preprocessing**: Cleans and preprocesses the text data — lowercasing, removing special characters, stripping whitespace, removing stopwords, and lemmatization. The processed data is then split into training and testing sets.
3.  **Model Training**: Trains the LightGBM classifier on the preprocessed training data.
4.  **Model Evaluation**: Evaluates the trained model on the test set — classification report, confusion matrix, and a **quality gate** (`params.yaml`'s `model_evaluation.min_accuracy`) that blocks a regressed model from ever reaching the registration stage.
5.  **Model Registration**: Registers the model in MLflow and **promotes it straight to the `Production` stage** (archiving whatever was previously in Production) — since the quality gate already vetted it, no manual promotion step is needed.

The entire pipeline can be executed with a single command (`dvc repro`), which runs every stage in the correct order. The pipeline is defined in `dvc.yaml`, parameters (including the MLflow tracking URI default and quality-gate threshold) live in `params.yaml`.

Every run also writes `reports/metrics.json` and `reports/confusion_matrix_data.csv` as DVC-tracked `metrics`/`plots` outputs, so **`dvc metrics diff`** and **`dvc plots diff`** show exactly how a change affected model quality — including a rendered confusion-matrix comparison — directly from git history, without opening MLflow.

The experimentation process, including baseline models and hyperparameter tuning, is documented in the Jupyter notebooks inside `/notebooks`.

### Model Performance

On the held-out test set, the LightGBM classifier reaches **~78% accuracy** across the three sentiment classes (negative / neutral / positive):

![Confusion Matrix](confusion_matrix_Test%20Data.png)

## CI/CD Pipeline

### Build & Deploy — `.github/workflows/cicd.yaml`

Every push to `main` (excluding README-only changes) runs:

1.  **Continuous Integration** — lints with `flake8`, and runs the full `pytest` suite (62 tests) with a 60% coverage gate.
2.  **Continuous Delivery** — builds the Flask app's Docker image, tags it with the **commit SHA** (not just `latest`, so any past build can be redeployed deterministically), and pushes it to **Amazon ECR**.
3.  **Continuous Deployment** — a self-hosted runner records the currently-running image (for rollback), pulls and starts the new SHA-tagged image with `--restart unless-stopped`, and polls `/health`. Only if the health check passes does `latest` get retagged to point at the new build; **if it fails, the previous image is automatically redeployed** and the job is marked failed.

### Pipeline Validation — `.github/workflows/pipeline-validation.yaml`

A separate, path-triggered workflow (fires only on changes to `src/data/`, `src/model/`, `dvc.yaml`, `dvc.lock`, or `params.yaml` — or manually via `workflow_dispatch`) that:

*   Runs `dvc repro model_evaluation` to confirm the pipeline still reproduces end-to-end and clears the accuracy gate, using an isolated local MLflow store so it can never write to the shared tracking server.
*   Deliberately excludes the `model_registration` stage, so this workflow can **never** promote a model to production on its own.
*   Posts a `dvc metrics diff` / `dvc plots diff` against the previous commit, uploading the rendered plots as a downloadable build artifact.

## Security & Observability

*   **Optional API-key auth**: set the `API_KEY` environment variable and every route except `/` and `/health` requires a matching `X-API-Key` header (compared in constant time). Left unset, the API is open — a safe default for local development.
*   **Rate limiting**: configurable per-IP request limits via `Flask-Limiter` (`RATELIMIT_ENABLED`, `DEFAULT_RATE_LIMITS`).
*   **Configurable CORS**: restrict `ALLOWED_ORIGINS` in production instead of the permissive local-dev default.
*   **Structured JSON logs**: every request logs `request_id`, `method`, `path`, `status`, and `duration_ms` as a single JSON line.
*   **`/health` endpoint**: reports whether the model/vectorizer loaded successfully — used by Docker's `HEALTHCHECK` and the CI/CD rollback logic above.

## Testing

```bash
pytest tests/ -v --cov=flask_app --cov=src --cov-report=term-missing --cov-fail-under=60
```

62 tests cover the Flask API (including API-key enforcement), the DVC pipeline stages (ingestion, preprocessing, model building, evaluation, registration), and preprocessing logic — with a CI-enforced 60% coverage floor.

## Setup and Usage

### Prerequisites
*   [Git](https://git-scm.com/downloads)
*   Python 3.11 (via [Conda](https://docs.conda.io/en/latest/miniconda.html) or your environment manager of choice).
*   A valid **YouTube Data API Key**, from the [Google Cloud Console](https://console.cloud.google.com/).

### Backend Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Trilokuday3/Automated-Sentiment-Analysis-Pipeline-with-CI-CD.git
    cd Automated-Sentiment-Analysis-Pipeline-with-CI-CD
    ```

2.  **Create and activate an environment, then install dependencies:**
    ```bash
    conda create -n youtube python=3.11 -y
    conda activate youtube
    pip install -r requirements.txt -r requirements-dev.txt
    python -m nltk.downloader stopwords wordnet
    ```

3.  **(Optional) Configure the backend** by setting environment variables — see [Configuration](#configuration) below. All of them have safe local-dev defaults, so this step can be skipped entirely.

4.  **Run the Flask application:**
    ```bash
    python flask_app/app.py
    ```
    The backend server will now be running on `http://localhost:8080` (matching what Docker/production use — see `Dockerfile`).

### Frontend Setup

1.  **Load the Chrome Extension:**
    *   Open Google Chrome and navigate to `chrome://extensions`.
    *   Enable "Developer mode" (top-right toggle).
    *   Click "Load unpacked" and select the `yt-chrome-plugin-frontend` directory.
    *   The "YouTube Sentiment Insights" extension will appear in your toolbar.

2.  **Configure it:**
    *   Click the extension icon, then "Open Settings" (or right-click the icon → Options).
    *   Enter your **YouTube Data API Key**, the **Backend API URL** (`http://localhost:8080` for local dev), and — only if you set `API_KEY` on the backend — the matching **Backend API Key**.
    *   Save. The extension will request permission to reach your backend's origin the first time you save a non-localhost URL (a Manifest V3 requirement).

### Usage

1.  Navigate to any YouTube video page.
2.  Click the "YouTube Sentiment Insights" icon in your Chrome toolbar.
3.  The extension fetches and analyzes comments, displaying results within a few seconds.

## Configuration

All configuration is via environment variables (or a `.env` file in the repo root), read by `flask_app/app.py`. Every one of these has a safe default for local development.

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `./lgbm_model.pkl` | Local pickle path for the classifier (used unless `MLFLOW_MODEL_URI` is set). |
| `VECTORIZER_PATH` | `./tfidf_vectorizer.pkl` | Local pickle path for the TF-IDF vectorizer. |
| `MLFLOW_MODEL_URI` | *(unset)* | If set (e.g. `models:/my_model/Production`), loads the model from the MLflow registry instead of the local pickle. |
| `MLFLOW_TRACKING_URI` | *(unset)* | Overrides the MLflow tracking server URI. |
| `PORT` | `8080` | Port the Flask dev server binds to. |
| `FLASK_DEBUG` | `false` | Enables Flask debug mode. |
| `MAX_COMMENTS` | `2000` | Max comments accepted per request. |
| `ALLOWED_ORIGINS` | `*` | Comma-separated list of allowed CORS origins. |
| `RATELIMIT_ENABLED` | `true` | Toggles rate limiting. |
| `DEFAULT_RATE_LIMITS` | `200 per minute` | Default per-IP rate limit. |
| `RATELIMIT_STORAGE_URI` | `memory://` | Backing store for the rate limiter. |
| `API_KEY` | *(unset)* | If set, all routes except `/` and `/health` require a matching `X-API-Key` header. |

## API Endpoints

All endpoints below (except `/` and `/health`) require the `X-API-Key` header if the backend has `API_KEY` set.

#### `GET /health`
*   **Description**: Reports whether the model/vectorizer loaded successfully. Not API-key-protected (used by Docker healthchecks and CI/CD).
*   **Response**: `{ "status": "ok", "model_loaded": true, "vectorizer_loaded": true }`

#### `POST /predict`
*   **Description**: Predicts sentiment for a list of comments.
*   **Request Body**: `{ "comments": ["This is a great video!", "I did not like it."] }`
*   **Response**: `[{ "comment": "...", "sentiment": "1" }, ...]`

#### `POST /predict_with_timestamps`
*   **Description**: Predicts the sentiment for a list of comments, including their timestamps.
*   **Request Body**:
    ```json
    {
      "comments": [
        { "text": "This is a great video!", "timestamp": "2023-10-27T10:00:00Z" },
        { "text": "I did not like it.", "timestamp": "2023-10-27T11:00:00Z" }
      ]
    }
    ```
*   **Response**:
    ```json
    [
      { "comment": "This is a great video!", "sentiment": "1", "timestamp": "2023-10-27T10:00:00Z" },
      { "comment": "I did not like it.", "sentiment": "-1", "timestamp": "2023-10-27T11:00:00Z" }
    ]
    ```

#### `POST /generate_chart`
*   **Description**: Generates a pie chart image from sentiment counts.
*   **Request Body**: `{ "sentiment_counts": { "1": 150, "0": 50, "-1": 25 } }`
*   **Response**: An image file (`image/png`).

#### `POST /generate_wordcloud`
*   **Description**: Generates a word cloud image from a list of comments.
*   **Request Body**: `{ "comments": ["This is a great video!", "I learned so much."] }`
*   **Response**: An image file (`image/png`).

#### `POST /generate_trend_graph`
*   **Description**: Generates a sentiment trend graph from a list of sentiment data points.
*   **Request Body**:
    ```json
    {
      "sentiment_data": [
        { "timestamp": "2023-10-27T10:00:00Z", "sentiment": "1" },
        { "timestamp": "2023-10-28T11:00:00Z", "sentiment": "-1" }
      ]
    }
    ```
*   **Response**: An image file (`image/png`).
