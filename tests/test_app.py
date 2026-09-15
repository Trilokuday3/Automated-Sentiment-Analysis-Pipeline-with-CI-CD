import pytest

import flask_app.app as app_module
from flask_app.app import app, preprocess_comment


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


# --- API key enforcement ---

def test_no_api_key_required_by_default(client):
    # API_KEY is unset in the test environment, so auth stays disabled.
    response = client.post('/predict', json={"comments": ["great video"]})
    assert response.status_code == 200


def test_protected_route_rejects_missing_api_key(client, monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "secret123")
    response = client.post('/predict', json={"comments": ["great video"]})
    assert response.status_code == 401
    assert "error" in response.get_json()


def test_protected_route_rejects_wrong_api_key(client, monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "secret123")
    response = client.post('/predict', json={"comments": ["great video"]}, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_protected_route_accepts_correct_api_key(client, monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "secret123")
    response = client.post('/predict', json={"comments": ["great video"]}, headers={"X-API-Key": "secret123"})
    assert response.status_code == 200


def test_home_and_health_exempt_even_when_api_key_configured(client, monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "secret123")
    assert client.get('/').status_code == 200
    assert client.get('/health').status_code == 200


# --- preprocess_comment ---

def test_preprocess_lowercases_and_strips():
    assert preprocess_comment("  Great VIDEO  ") == "great video"


def test_preprocess_removes_stopwords():
    result = preprocess_comment("this is a really good video")
    assert "is" not in result.split()
    assert "a" not in result.split()


def test_preprocess_keeps_negation_words():
    result = preprocess_comment("this was not good")
    assert "not" in result.split()


# --- GET / ---

def test_home_ok(client):
    response = client.get('/')
    assert response.status_code == 200


# --- GET /health ---

def test_health_ok(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["vectorizer_loaded"] is True
    assert data["api_version"] == "v1"
    assert "alerts" in data


def test_monitoring_dashboard_ok(client):
    response = client.get('/api/v1/monitoring/dashboard')
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert "monitoring" in payload


# --- POST /predict_with_timestamps ---

def test_predict_with_timestamps_valid(client):
    payload = {
        "comments": [
            {"text": "This is a great video!", "timestamp": "2023-10-27T10:00:00Z"},
            {"text": "I did not like it.", "timestamp": "2023-10-27T11:00:00Z"},
        ]
    }
    response = client.post('/predict_with_timestamps', json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert len(data) == 2
    for item in data:
        assert set(item.keys()) == {"comment", "sentiment", "timestamp"}


def test_predict_with_timestamps_missing_comments(client):
    response = client.post('/predict_with_timestamps', json={})
    assert response.status_code == 400


def test_predict_with_timestamps_malformed_item_returns_400(client):
    payload = {"comments": [{"timestamp": "2023-10-27T10:00:00Z"}]}  # missing "text"
    response = client.post('/predict_with_timestamps', json=payload)
    assert response.status_code == 400


def test_predict_with_timestamps_internal_error_returns_500(client, monkeypatch):
    monkeypatch.setattr(app_module.model, "predict", lambda X: (_ for _ in ()).throw(RuntimeError("boom")))
    payload = {"comments": [{"text": "great video", "timestamp": "2023-10-27T10:00:00Z"}]}
    response = client.post('/predict_with_timestamps', json=payload)
    assert response.status_code == 500
    assert "error" in response.get_json()


# --- POST /predict ---

def test_predict_valid(client):
    payload = {"comments": ["This is a great video!", "I did not like it."]}
    response = client.post('/predict', json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert len(data) == 2
    for item in data:
        assert set(item.keys()) == {"comment", "sentiment"}


def test_predict_missing_comments(client):
    response = client.post('/predict', json={})
    assert response.status_code == 400


def test_predict_non_string_comment_returns_400(client):
    response = client.post('/predict', json={"comments": [{"not": "a string"}]})
    assert response.status_code == 400


def test_predict_too_many_comments_returns_400(client):
    response = client.post('/predict', json={"comments": ["ok"] * (app_module.MAX_COMMENTS + 1)})
    assert response.status_code == 400


def test_predict_internal_error_returns_500(client, monkeypatch):
    monkeypatch.setattr(app_module.model, "predict", lambda X: (_ for _ in ()).throw(RuntimeError("boom")))
    response = client.post('/predict', json={"comments": ["great video"]})
    assert response.status_code == 500
    assert "error" in response.get_json()


# --- POST /generate_chart ---

def test_generate_chart_valid(client):
    payload = {"sentiment_counts": {"1": 150, "0": 50, "-1": 25}}
    response = client.post('/generate_chart', json=payload)
    assert response.status_code == 200
    assert response.content_type == 'image/png'


def test_generate_chart_missing_counts(client):
    response = client.post('/generate_chart', json={})
    assert response.status_code == 400


def test_generate_chart_all_zero_counts_returns_400(client):
    payload = {"sentiment_counts": {"1": 0, "0": 0, "-1": 0}}
    response = client.post('/generate_chart', json=payload)
    assert response.status_code == 400


def test_generate_chart_non_numeric_counts_returns_400(client):
    payload = {"sentiment_counts": {"1": "not-a-number"}}
    response = client.post('/generate_chart', json=payload)
    assert response.status_code == 400


def test_generate_chart_internal_error_returns_500(client, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(app_module.plt, "pie", raise_error)
    payload = {"sentiment_counts": {"1": 150, "0": 50, "-1": 25}}
    response = client.post('/generate_chart', json=payload)
    assert response.status_code == 500
    assert "error" in response.get_json()


# --- POST /generate_wordcloud ---

def test_generate_wordcloud_valid(client):
    payload = {"comments": ["This is a great video!", "I learned so much."]}
    response = client.post('/generate_wordcloud', json=payload)
    assert response.status_code == 200
    assert response.content_type == 'image/png'


def test_generate_wordcloud_missing_comments(client):
    response = client.post('/generate_wordcloud', json={})
    assert response.status_code == 400


def test_generate_wordcloud_non_string_comment_returns_400(client):
    response = client.post('/generate_wordcloud', json={"comments": [None]})
    assert response.status_code == 400


def test_generate_wordcloud_internal_error_returns_500(client, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(app_module, "WordCloud", raise_error)
    payload = {"comments": ["This is a great video!"]}
    response = client.post('/generate_wordcloud', json=payload)
    assert response.status_code == 500
    assert "error" in response.get_json()


# --- POST /generate_trend_graph ---

def test_generate_trend_graph_valid(client):
    payload = {
        "sentiment_data": [
            {"timestamp": "2023-10-27T10:00:00Z", "sentiment": "1"},
            {"timestamp": "2023-10-28T11:00:00Z", "sentiment": "-1"},
        ]
    }
    response = client.post('/generate_trend_graph', json=payload)
    assert response.status_code == 200
    assert response.content_type == 'image/png'


def test_generate_trend_graph_missing_data(client):
    response = client.post('/generate_trend_graph', json={})
    assert response.status_code == 400


def test_generate_trend_graph_missing_timestamp_field_returns_400(client):
    payload = {"sentiment_data": [{"sentiment": "1"}]}  # missing "timestamp"
    response = client.post('/generate_trend_graph', json=payload)
    assert response.status_code == 400


def test_generate_trend_graph_internal_error_returns_500(client, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(app_module.pd, "to_datetime", raise_error)
    payload = {"sentiment_data": [{"timestamp": "2023-10-27T10:00:00Z", "sentiment": "1"}]}
    response = client.post('/generate_trend_graph', json=payload)
    assert response.status_code == 500
    assert "error" in response.get_json()
