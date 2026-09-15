from flask_app.app import app


def test_extension_to_backend_flow_smoke():
    app.config['TESTING'] = True
    comments = [
        {"text": "Great tutorial", "timestamp": "2024-01-01T00:00:00Z"},
        {"text": "Not useful for me", "timestamp": "2024-01-02T00:00:00Z"},
    ]

    with app.test_client() as client:
        prediction_resp = client.post("/api/v1/predict_with_timestamps", json={"comments": comments})
        assert prediction_resp.status_code == 200
        predictions = prediction_resp.get_json()
        assert len(predictions) == 2

        counts = {"1": 0, "0": 0, "-1": 0}
        for item in predictions:
            counts[str(item["sentiment"])] = counts.get(str(item["sentiment"]), 0) + 1

        chart_resp = client.post("/api/v1/generate_chart", json={"sentiment_counts": counts})
        assert chart_resp.status_code == 200
        assert chart_resp.content_type == "image/png"

        trend_payload = {
            "sentiment_data": [
                {"timestamp": item["timestamp"], "sentiment": str(item["sentiment"])}
                for item in predictions
            ]
        }
        trend_resp = client.post("/api/v1/generate_trend_graph", json=trend_payload)
        assert trend_resp.status_code == 200
        assert trend_resp.content_type == "image/png"
