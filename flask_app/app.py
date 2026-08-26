import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend before importing pyplot

import hmac
import json
import logging
import os
import time
import uuid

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
# If set, every request except the exempt paths below must send a matching X-API-Key header.
# Left unset, auth is disabled - a safe default for local dev / a fresh clone with no .env.
API_KEY = os.getenv('API_KEY')

app = Flask(__name__)
CORS(app, origins='*' if ALLOWED_ORIGINS == '*' else ALLOWED_ORIGINS.split(','))

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[DEFAULT_RATE_LIMITS],
    storage_uri=RATELIMIT_STORAGE_URI,
    enabled=RATELIMIT_ENABLED,
)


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
        return jsonify({"error": "Missing or invalid API key"}), 401
    return None


@app.after_request
def _log_request(response):
    duration_ms = round((time.time() - g.get('start_time', time.time())) * 1000, 2)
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
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "vectorizer_loaded": vectorizer is not None})


@app.route('/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():
    data = request.json or {}
    comments_data = data.get('comments')

    if not comments_data or not isinstance(comments_data, list):
        return jsonify({"error": "No comments provided"}), 400

    if len(comments_data) > MAX_COMMENTS:
        return jsonify({"error": f"Too many comments; max {MAX_COMMENTS} per request"}), 400

    for item in comments_data:
        if not isinstance(item, dict) or not isinstance(item.get('text'), str) or not isinstance(item.get('timestamp'), str):
            return jsonify({"error": "Each comment must be an object with string 'text' and 'timestamp' fields"}), 400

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

        # Convert predictions to strings for consistency
        predictions = [str(pred) for pred in predictions]
    except Exception as e:
        logger.error("Error in /predict_with_timestamps: %s", e)
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    # Return the response with original comments, predicted sentiments, and timestamps
    response = [
        {"comment": comment, "sentiment": sentiment, "timestamp": timestamp}
        for comment, sentiment, timestamp in zip(comments, predictions, timestamps)
    ]
    return jsonify(response)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or {}
    comments = data.get('comments')

    if not comments or not isinstance(comments, list):
        return jsonify({"error": "No comments provided"}), 400

    if len(comments) > MAX_COMMENTS:
        return jsonify({"error": f"Too many comments; max {MAX_COMMENTS} per request"}), 400

    if not all(isinstance(comment, str) for comment in comments):
        return jsonify({"error": "All comments must be strings"}), 400

    try:
        # Preprocess each comment before vectorizing
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]

        # Transform comments using the vectorizer
        transformed_comments = vectorizer.transform(preprocessed_comments)

        # Convert the sparse matrix to dense format
        dense_comments = transformed_comments.toarray()  # Convert to dense array

        # Make predictions
        predictions = _predict(dense_comments)
    except Exception as e:
        logger.error("Error in /predict: %s", e)
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    # Return the response with original comments and predicted sentiments
    response = [{"comment": comment, "sentiment": sentiment} for comment, sentiment in zip(comments, predictions)]
    return jsonify(response)


@app.route('/generate_chart', methods=['POST'])
def generate_chart():
    data = request.get_json() or {}
    sentiment_counts = data.get('sentiment_counts')

    if not sentiment_counts or not isinstance(sentiment_counts, dict):
        return jsonify({"error": "No sentiment counts provided"}), 400

    try:
        sizes = [
            int(sentiment_counts.get('1', 0)),
            int(sentiment_counts.get('0', 0)),
            int(sentiment_counts.get('-1', 0)),
        ]
    except (TypeError, ValueError):
        return jsonify({"error": "Sentiment counts must be numeric"}), 400

    if sum(sizes) == 0:
        return jsonify({"error": "Sentiment counts sum to zero"}), 400

    try:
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

        # Return the image as a response
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_chart: {e}")
        return jsonify({"error": f"Chart generation failed: {str(e)}"}), 500


@app.route('/generate_wordcloud', methods=['POST'])
def generate_wordcloud():
    data = request.get_json() or {}
    comments = data.get('comments')

    if not comments or not isinstance(comments, list):
        return jsonify({"error": "No comments provided"}), 400

    if len(comments) > MAX_COMMENTS:
        return jsonify({"error": f"Too many comments; max {MAX_COMMENTS} per request"}), 400

    if not all(isinstance(comment, str) for comment in comments):
        return jsonify({"error": "All comments must be strings"}), 400

    try:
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

        # Return the image as a response
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_wordcloud: {e}")
        return jsonify({"error": f"Word cloud generation failed: {str(e)}"}), 500


@app.route('/generate_trend_graph', methods=['POST'])
def generate_trend_graph():
    data = request.get_json() or {}
    sentiment_data = data.get('sentiment_data')

    if not sentiment_data or not isinstance(sentiment_data, list):
        return jsonify({"error": "No sentiment data provided"}), 400

    for item in sentiment_data:
        if not isinstance(item, dict) or 'timestamp' not in item or 'sentiment' not in item:
            return jsonify({"error": "Each sentiment data point needs 'timestamp' and 'sentiment' fields"}), 400

    try:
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

        # Return the image as a response
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_trend_graph: {e}")
        return jsonify({"error": f"Trend graph generation failed: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=DEBUG)
