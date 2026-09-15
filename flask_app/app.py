import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend before importing pyplot

import hmac
import json
import logging
import os
import time
import uuid
import hashlib
from collections import Counter, deque
from statistics import mean

from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_file, g
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import io
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import mlflow
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.dates as mdates
import pickle
import boto3
from botocore.exceptions import BotoCoreError, ClientError

load_dotenv()


class JsonFormatter(logging.Formatter):
    """Emits one JSON object per log line so logs are grep/parse-able (CloudWatch, jq, etc.)."""

    def format(self, record):
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        extra_fields = getattr(record, "extra_fields", None)
        if extra_fields:
            payload.update(extra_fields)
        return json.dumps(payload)


_log_handler = logging.StreamHandler()
_log_handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[_log_handler])
logger = logging.getLogger(__name__)

# --- Configuration (all overridable via environment / .env, safe defaults for local dev) ---
MODEL_PATH = os.getenv('MODEL_PATH', './lgbm_model.pkl')
VECTORIZER_PATH = os.getenv('VECTORIZER_PATH', './tfidf_vectorizer.pkl')
# If set, the model is loaded from the MLflow Model Registry instead of the local pickle
# (e.g. "models:/my_model/Production"). Leave unset to keep the current pickle-based behavior.
MLFLOW_MODEL_URI = os.getenv('MLFLOW_MODEL_URI')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI')
PORT = int(os.getenv('PORT', '8080'))
DEBUG = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'
MAX_COMMENTS = int(os.getenv('MAX_COMMENTS', '2000'))
ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', '*')
RATELIMIT_STORAGE_URI = os.getenv('RATELIMIT_STORAGE_URI', 'memory://')
DEFAULT_RATE_LIMITS = os.getenv('DEFAULT_RATE_LIMITS', '200 per minute')
RATELIMIT_ENABLED = os.getenv('RATELIMIT_ENABLED', 'true').lower() == 'true'
MONITORING_WINDOW_SIZE = int(os.getenv('MONITORING_WINDOW_SIZE', '200'))
LATENCY_ALERT_MS = float(os.getenv('LATENCY_ALERT_MS', '750'))
DRIFT_ALERT_THRESHOLD = float(os.getenv('DRIFT_ALERT_THRESHOLD', '0.25'))
CHART_CACHE_TTL_SECONDS = int(os.getenv('CHART_CACHE_TTL_SECONDS', '300'))
SHADOW_MODEL_PATH = os.getenv('SHADOW_MODEL_PATH')
SHADOW_VECTORIZER_PATH = os.getenv('SHADOW_VECTORIZER_PATH', VECTORIZER_PATH)
SECRET_MANAGER_REGION = os.getenv('SECRET_MANAGER_REGION')
API_KEY_SECRET_NAME = os.getenv('API_KEY_SECRET_NAME')
MLFLOW_TRACKING_URI_SECRET_NAME = os.getenv('MLFLOW_TRACKING_URI_SECRET_NAME')
# If set, every request except the exempt paths below must send a matching X-API-Key header.
# Left unset, auth is disabled - a safe default for local dev / a fresh clone with no .env.
API_KEY = os.getenv('API_KEY')


def _load_secret(secret_name):
    if not secret_name:
        return None
    try:
        session = boto3.session.Session(region_name=SECRET_MANAGER_REGION)
        client = session.client(service_name='secretsmanager')
        response = client.get_secret_value(SecretId=secret_name)
        secret = response.get('SecretString')
        if secret:
            return secret
    except (BotoCoreError, ClientError) as exc:
        logger.warning("Failed to read secret %s: %s", secret_name, exc)
    return None


if API_KEY_SECRET_NAME:
    API_KEY = _load_secret(API_KEY_SECRET_NAME) or API_KEY
if MLFLOW_TRACKING_URI_SECRET_NAME:
    MLFLOW_TRACKING_URI = _load_secret(MLFLOW_TRACKING_URI_SECRET_NAME) or MLFLOW_TRACKING_URI

app = Flask(__name__)
CORS(app, origins='*' if ALLOWED_ORIGINS == '*' else ALLOWED_ORIGINS.split(','))

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[DEFAULT_RATE_LIMITS],
    storage_uri=RATELIMIT_STORAGE_URI,
    enabled=RATELIMIT_ENABLED,
)


def error_response(error_code, message, status_code, details=None):
    payload = {"error": {"code": error_code, "message": message}}
    if details:
        payload["error"]["details"] = details
    return jsonify(payload), status_code


def _parse_baseline_distribution():
    raw = os.getenv('BASELINE_CLASS_DISTRIBUTION', '{"1":0.4,"0":0.4,"-1":0.2}')
    try:
        baseline = json.loads(raw)
        return {str(k): float(v) for k, v in baseline.items()}
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"1": 0.4, "0": 0.4, "-1": 0.2}


BASELINE_CLASS_DISTRIBUTION = _parse_baseline_distribution()


class MonitoringState:
    def __init__(self, window_size):
        self.window_size = window_size
        self.latencies_ms = deque(maxlen=window_size)
        self.prediction_labels = deque(maxlen=window_size)
        self.status_counts = Counter()
        self.shadow_total = 0
        self.shadow_disagreement = 0

    def track_request(self, latency_ms, status_code):
        self.latencies_ms.append(latency_ms)
        self.status_counts[str(status_code)] += 1

    def track_predictions(self, labels):
        for label in labels:
            self.prediction_labels.append(str(label))

    def track_shadow(self, prod_predictions, shadow_predictions):
        for prod, shadow in zip(prod_predictions, shadow_predictions):
            self.shadow_total += 1
            if str(prod) != str(shadow):
                self.shadow_disagreement += 1

    def _current_distribution(self):
        if not self.prediction_labels:
            return {"1": 0.0, "0": 0.0, "-1": 0.0}
        counts = Counter(self.prediction_labels)
        total = len(self.prediction_labels)
        return {key: counts.get(key, 0) / total for key in ["1", "0", "-1"]}

    def _drift_score(self):
        current_distribution = self._current_distribution()
        return sum(abs(current_distribution[k] - BASELINE_CLASS_DISTRIBUTION.get(k, 0.0)) for k in current_distribution)

    def snapshot(self):
        p95_latency = 0.0
        if self.latencies_ms:
            sorted_latencies = sorted(self.latencies_ms)
            index = max(int(0.95 * len(sorted_latencies)) - 1, 0)
            p95_latency = sorted_latencies[index]
        drift_score = self._drift_score()
        shadow_disagreement_rate = 0.0
        if self.shadow_total:
            shadow_disagreement_rate = self.shadow_disagreement / self.shadow_total
        return {
            "window_size": self.window_size,
            "latency_ms": {
                "avg": round(mean(self.latencies_ms), 2) if self.latencies_ms else 0.0,
                "p95": round(p95_latency, 2),
            },
            "prediction_distribution": self._current_distribution(),
            "baseline_distribution": BASELINE_CLASS_DISTRIBUTION,
            "drift_score": round(drift_score, 4),
            "status_counts": dict(self.status_counts),
            "shadow_evaluation": {
                "enabled": shadow_model is not None and shadow_vectorizer is not None,
                "total_compared": self.shadow_total,
                "disagreement_rate": round(shadow_disagreement_rate, 4),
            },
            "alerts": {
                "latency_alert": p95_latency > LATENCY_ALERT_MS,
                "drift_alert": drift_score > DRIFT_ALERT_THRESHOLD,
            }
        }


class ResponseCache:
    def __init__(self, ttl_seconds=300):
        self.ttl_seconds = ttl_seconds
        self._cache = {}

    def _purge(self):
        now = time.time()
        expired = [k for k, v in self._cache.items() if now - v["created_at"] > self.ttl_seconds]
        for k in expired:
            self._cache.pop(k, None)

    def _key(self, payload):
        normalized = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, payload):
        self._purge()
        item = self._cache.get(self._key(payload))
        return item["bytes"] if item else None

    def set(self, payload, content_bytes):
        self._purge()
        self._cache[self._key(payload)] = {"bytes": content_bytes, "created_at": time.time()}


chart_cache = ResponseCache(ttl_seconds=CHART_CACHE_TTL_SECONDS)
monitoring_state = MonitoringState(window_size=MONITORING_WINDOW_SIZE)


@app.before_request
def _start_request_timer():
    g.request_id = request.headers.get('X-Request-Id', str(uuid.uuid4()))
    g.start_time = time.time()


# Paths that must stay reachable without a key: '/' is just a welcome message, and '/health'
# is polled by Docker's HEALTHCHECK and the CD workflow's post-deploy health check, neither of
# which sends auth headers.
_API_KEY_EXEMPT_PATHS = {'/', '/health'}


@app.before_request
def _require_api_key():
    if not API_KEY or request.path in _API_KEY_EXEMPT_PATHS:
        return None
    provided_key = request.headers.get('X-API-Key', '')
    if not hmac.compare_digest(provided_key, API_KEY):
        return error_response("AUTHENTICATION_ERROR", "Missing or invalid API key", 401)
    return None


@app.after_request
def _log_request(response):
    duration_ms = round((time.time() - g.get('start_time', time.time())) * 1000, 2)
    monitoring_state.track_request(duration_ms, response.status_code)
    logger.info(
        "request completed",
        extra={"extra_fields": {
            "request_id": g.get('request_id'),
            "method": request.method,
            "path": request.path,
            "status": response.status_code,
            "duration_ms": duration_ms,
            "remote_addr": request.remote_addr,
        }}
    )
    response.headers['X-Request-Id'] = g.get('request_id', '')
    return response


# Define the preprocessing function
def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""
    try:
        # Convert to lowercase
        comment = comment.lower()

        # Remove trailing and leading whitespaces
        comment = comment.strip()

        # Remove newline characters
        comment = re.sub(r'\n', ' ', comment)

        # Remove non-alphanumeric characters, except punctuation
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        # Remove stopwords but retain important ones for sentiment analysis
        stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
        comment = ' '.join([word for word in comment.split() if word not in stop_words])

        # Lemmatize the words
        lemmatizer = WordNetLemmatizer()
        comment = ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])

        return comment
    except Exception as e:
        logger.error("Error in preprocessing comment: %s", e)
        return comment


def load_model_and_vectorizer():
    """Load the trained model and vectorizer.

    If MLFLOW_MODEL_URI is set, the model is pulled from the MLflow Model Registry so
    promoting a model there (e.g. to the "Production" stage) is enough to update what's
    served, without a redeploy. Otherwise falls back to the local pickle files, which is
    the historical/default behavior.
    """
    if MLFLOW_MODEL_URI:
        if MLFLOW_TRACKING_URI:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        logger.info("Loading model from MLflow registry: %s", MLFLOW_MODEL_URI)
        registry_model = mlflow.pyfunc.load_model(MLFLOW_MODEL_URI)
        with open(VECTORIZER_PATH, 'rb') as file:
            vectorizer = pickle.load(file)
        return registry_model, vectorizer

    logger.info("Loading model from local pickle files: %s, %s", MODEL_PATH, VECTORIZER_PATH)
    with open(MODEL_PATH, 'rb') as file:
        model = pickle.load(file)
    with open(VECTORIZER_PATH, 'rb') as file:
        vectorizer = pickle.load(file)
    return model, vectorizer


# Initialize the model and vectorizer
model, vectorizer = load_model_and_vectorizer()


def load_shadow_model_and_vectorizer():
    if not SHADOW_MODEL_PATH:
        return None, None
    try:
        with open(SHADOW_MODEL_PATH, 'rb') as model_file:
            shadow_model_ref = pickle.load(model_file)
        with open(SHADOW_VECTORIZER_PATH, 'rb') as vectorizer_file:
            shadow_vectorizer_ref = pickle.load(vectorizer_file)
        logger.info("Shadow model loaded for online comparison: %s", SHADOW_MODEL_PATH)
        return shadow_model_ref, shadow_vectorizer_ref
    except Exception as exc:
        logger.warning("Shadow model unavailable: %s", exc)
        return None, None


shadow_model, shadow_vectorizer = load_shadow_model_and_vectorizer()


def _predict(dense_comments):
    """Run model.predict, normalizing MLflow pyfunc's DataFrame output to a plain list."""
    predictions = model.predict(dense_comments)
    if hasattr(predictions, 'tolist'):
        predictions = predictions.tolist()
    else:
        predictions = list(predictions)
    return predictions


@app.route('/')
def home():
    return "Welcome to our flask api"


@app.route('/health')
@app.route('/api/v1/health')
def health():
    monitoring = monitoring_state.snapshot()
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
        "api_version": "v1",
        "alerts": monitoring["alerts"],
    })


@app.route('/monitoring/dashboard')
@app.route('/api/v1/monitoring/dashboard')
def monitoring_dashboard():
    return jsonify({"status": "ok", "api_version": "v1", "monitoring": monitoring_state.snapshot()})


@app.route('/predict_with_timestamps', methods=['POST'])
@app.route('/api/v1/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():
    data = request.json or {}
    comments_data = data.get('comments')

    if not comments_data or not isinstance(comments_data, list):
        return error_response("VALIDATION_ERROR", "No comments provided", 400)

    if len(comments_data) > MAX_COMMENTS:
        return error_response("VALIDATION_ERROR", f"Too many comments; max {MAX_COMMENTS} per request", 400)

    for item in comments_data:
        if not isinstance(item, dict) or not isinstance(item.get('text'), str) or not isinstance(item.get('timestamp'), str):
            return error_response("VALIDATION_ERROR", "Each comment must be an object with string 'text' and 'timestamp' fields", 400)

    try:
        comments = [item['text'] for item in comments_data]
        timestamps = [item['timestamp'] for item in comments_data]

        # Preprocess each comment before vectorizing
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]

        # Transform comments using the vectorizer
        transformed_comments = vectorizer.transform(preprocessed_comments)

        # Convert the sparse matrix to dense format
        dense_comments = transformed_comments.toarray()  # Convert to dense array

        # Make predictions
        predictions = _predict(dense_comments)
        monitoring_state.track_predictions(predictions)

        # Convert predictions to strings for consistency
        predictions = [str(pred) for pred in predictions]

        if shadow_model is not None and shadow_vectorizer is not None:
            shadow_dense = shadow_vectorizer.transform(preprocessed_comments).toarray()
            shadow_predictions = shadow_model.predict(shadow_dense)
            if hasattr(shadow_predictions, 'tolist'):
                shadow_predictions = shadow_predictions.tolist()
            monitoring_state.track_shadow(predictions, shadow_predictions)
    except Exception as e:
        logger.error("Error in /predict_with_timestamps: %s", e)
        return error_response("MODEL_INFERENCE_ERROR", f"Prediction failed: {str(e)}", 500)

    # Return the response with original comments, predicted sentiments, and timestamps
    response = [
        {"comment": comment, "sentiment": sentiment, "timestamp": timestamp}
        for comment, sentiment, timestamp in zip(comments, predictions, timestamps)
    ]
    return jsonify(response)


@app.route('/predict', methods=['POST'])
@app.route('/api/v1/predict', methods=['POST'])
def predict():
    data = request.json or {}
    comments = data.get('comments')

    if not comments or not isinstance(comments, list):
        return error_response("VALIDATION_ERROR", "No comments provided", 400)

    if len(comments) > MAX_COMMENTS:
        return error_response("VALIDATION_ERROR", f"Too many comments; max {MAX_COMMENTS} per request", 400)

    if not all(isinstance(comment, str) for comment in comments):
        return error_response("VALIDATION_ERROR", "All comments must be strings", 400)

    try:
        # Preprocess each comment before vectorizing
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]

        # Transform comments using the vectorizer
        transformed_comments = vectorizer.transform(preprocessed_comments)

        # Convert the sparse matrix to dense format
        dense_comments = transformed_comments.toarray()  # Convert to dense array

        # Make predictions
        predictions = _predict(dense_comments)
        monitoring_state.track_predictions(predictions)

        if shadow_model is not None and shadow_vectorizer is not None:
            shadow_dense = shadow_vectorizer.transform(preprocessed_comments).toarray()
            shadow_predictions = shadow_model.predict(shadow_dense)
            if hasattr(shadow_predictions, 'tolist'):
                shadow_predictions = shadow_predictions.tolist()
            monitoring_state.track_shadow(predictions, shadow_predictions)
    except Exception as e:
        logger.error("Error in /predict: %s", e)
        return error_response("MODEL_INFERENCE_ERROR", f"Prediction failed: {str(e)}", 500)

    # Return the response with original comments and predicted sentiments
    response = [{"comment": comment, "sentiment": sentiment} for comment, sentiment in zip(comments, predictions)]
    return jsonify(response)


@app.route('/generate_chart', methods=['POST'])
@app.route('/api/v1/generate_chart', methods=['POST'])
def generate_chart():
    data = request.get_json() or {}
    sentiment_counts = data.get('sentiment_counts')

    if not sentiment_counts or not isinstance(sentiment_counts, dict):
        return error_response("VALIDATION_ERROR", "No sentiment counts provided", 400)

    try:
        sizes = [
            int(sentiment_counts.get('1', 0)),
            int(sentiment_counts.get('0', 0)),
            int(sentiment_counts.get('-1', 0)),
        ]
    except (TypeError, ValueError):
        return error_response("VALIDATION_ERROR", "Sentiment counts must be numeric", 400)

    if sum(sizes) == 0:
        return error_response("VALIDATION_ERROR", "Sentiment counts sum to zero", 400)

    try:
        cached = chart_cache.get({"endpoint": "generate_chart", "sentiment_counts": sentiment_counts})
        if cached:
            return send_file(io.BytesIO(cached), mimetype='image/png')
        # Prepare data for the pie chart
        labels = ['Positive', 'Neutral', 'Negative']
        colors = ['#36A2EB', '#C9CBCF', '#FF6384']  # Blue, Gray, Red

        # Generate the pie chart
        plt.figure(figsize=(6, 6))
        plt.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=140,
            textprops={'color': 'w'}
        )
        plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

        # Save the chart to a BytesIO object
        img_io = io.BytesIO()
        plt.savefig(img_io, format='PNG', transparent=True)
        img_io.seek(0)
        plt.close()

        content = img_io.getvalue()
        chart_cache.set({"endpoint": "generate_chart", "sentiment_counts": sentiment_counts}, content)
        return send_file(io.BytesIO(content), mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_chart: {e}")
        return error_response("CHART_GENERATION_ERROR", f"Chart generation failed: {str(e)}", 500)


@app.route('/generate_wordcloud', methods=['POST'])
@app.route('/api/v1/generate_wordcloud', methods=['POST'])
def generate_wordcloud():
    data = request.get_json() or {}
    comments = data.get('comments')

    if not comments or not isinstance(comments, list):
        return error_response("VALIDATION_ERROR", "No comments provided", 400)

    if len(comments) > MAX_COMMENTS:
        return error_response("VALIDATION_ERROR", f"Too many comments; max {MAX_COMMENTS} per request", 400)

    if not all(isinstance(comment, str) for comment in comments):
        return error_response("VALIDATION_ERROR", "All comments must be strings", 400)

    try:
        cached = chart_cache.get({"endpoint": "generate_wordcloud", "comments": comments})
        if cached:
            return send_file(io.BytesIO(cached), mimetype='image/png')
        # Preprocess comments
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]

        # Combine all comments into a single string
        text = ' '.join(preprocessed_comments)

        # Generate the word cloud
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='black',
            colormap='Blues',
            stopwords=set(stopwords.words('english')),
            collocations=False
        ).generate(text)

        # Save the word cloud to a BytesIO object
        img_io = io.BytesIO()
        wordcloud.to_image().save(img_io, format='PNG')
        img_io.seek(0)

        content = img_io.getvalue()
        chart_cache.set({"endpoint": "generate_wordcloud", "comments": comments}, content)
        return send_file(io.BytesIO(content), mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_wordcloud: {e}")
        return error_response("WORDCLOUD_GENERATION_ERROR", f"Word cloud generation failed: {str(e)}", 500)


@app.route('/generate_trend_graph', methods=['POST'])
@app.route('/api/v1/generate_trend_graph', methods=['POST'])
def generate_trend_graph():
    data = request.get_json() or {}
    sentiment_data = data.get('sentiment_data')

    if not sentiment_data or not isinstance(sentiment_data, list):
        return error_response("VALIDATION_ERROR", "No sentiment data provided", 400)

    for item in sentiment_data:
        if not isinstance(item, dict) or 'timestamp' not in item or 'sentiment' not in item:
            return error_response("VALIDATION_ERROR", "Each sentiment data point needs 'timestamp' and 'sentiment' fields", 400)

    try:
        cached = chart_cache.get({"endpoint": "generate_trend_graph", "sentiment_data": sentiment_data})
        if cached:
            return send_file(io.BytesIO(cached), mimetype='image/png')
        # Convert sentiment_data to DataFrame
        df = pd.DataFrame(sentiment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Set the timestamp as the index
        df.set_index('timestamp', inplace=True)

        # Ensure the 'sentiment' column is numeric
        df['sentiment'] = df['sentiment'].astype(int)

        # Map sentiment values to labels
        sentiment_labels = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}

        # Resample the data over monthly intervals and count sentiments
        monthly_counts = df.resample('ME')['sentiment'].value_counts().unstack(fill_value=0)

        # Calculate total counts per month
        monthly_totals = monthly_counts.sum(axis=1)

        # Calculate percentages
        monthly_percentages = (monthly_counts.T / monthly_totals).T * 100

        # Ensure all sentiment columns are present
        for sentiment_value in [-1, 0, 1]:
            if sentiment_value not in monthly_percentages.columns:
                monthly_percentages[sentiment_value] = 0

        # Sort columns by sentiment value
        monthly_percentages = monthly_percentages[[-1, 0, 1]]

        # Plotting
        plt.figure(figsize=(12, 6))

        colors = {
            -1: 'red',     # Negative sentiment
            0: 'gray',     # Neutral sentiment
            1: 'green'     # Positive sentiment
        }

        for sentiment_value in [-1, 0, 1]:
            plt.plot(
                monthly_percentages.index,
                monthly_percentages[sentiment_value],
                marker='o',
                linestyle='-',
                label=sentiment_labels[sentiment_value],
                color=colors[sentiment_value]
            )

        plt.title('Monthly Sentiment Percentage Over Time')
        plt.xlabel('Month')
        plt.ylabel('Percentage of Comments (%)')
        plt.grid(True)
        plt.xticks(rotation=45)

        # Format the x-axis dates
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))

        plt.legend()
        plt.tight_layout()

        # Save the trend graph to a BytesIO object
        img_io = io.BytesIO()
        plt.savefig(img_io, format='PNG')
        img_io.seek(0)
        plt.close()

        content = img_io.getvalue()
        chart_cache.set({"endpoint": "generate_trend_graph", "sentiment_data": sentiment_data}, content)
        return send_file(io.BytesIO(content), mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_trend_graph: {e}")
        return error_response("TREND_GENERATION_ERROR", f"Trend graph generation failed: {str(e)}", 500)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=DEBUG)
