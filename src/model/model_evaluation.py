import numpy as np
import pandas as pd
import pickle
import logging
import sys
import yaml
import mlflow
import mlflow.sklearn
from sklearn.metrics import classification_report, confusion_matrix, brier_score_loss
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import matplotlib.pyplot as plt
import seaborn as sns
import json
from mlflow.models import infer_signature

# logging configuration
logger = logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_evaluation_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        df.fillna('', inplace=True)  # Fill any NaN values
        logger.debug('Data loaded and NaNs filled from %s', file_path)
        return df
    except Exception as e:
        logger.error('Error loading data from %s: %s', file_path, e)
        raise


def load_model(model_path: str):
    """Load the trained model."""
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        logger.debug('Model loaded from %s', model_path)
        return model
    except Exception as e:
        logger.error('Error loading model from %s: %s', model_path, e)
        raise


def load_vectorizer(vectorizer_path: str) -> TfidfVectorizer:
    """Load the saved TF-IDF vectorizer."""
    try:
        with open(vectorizer_path, 'rb') as file:
            vectorizer = pickle.load(file)
        logger.debug('TF-IDF vectorizer loaded from %s', vectorizer_path)
        return vectorizer
    except Exception as e:
        logger.error('Error loading vectorizer from %s: %s', vectorizer_path, e)
        raise


def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters loaded from %s', params_path)
        return params
    except Exception as e:
        logger.error('Error loading parameters from %s: %s', params_path, e)
        raise


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray):
    """Evaluate the model and log classification metrics and confusion matrix."""
    try:
        # Predict and calculate classification metrics
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        logger.debug('Model evaluation completed')

        return report, cm, y_pred
    except Exception as e:
        logger.error('Error during model evaluation: %s', e)
        raise


def log_confusion_matrix(cm, dataset_name):
    """Log confusion matrix as an artifact."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix for {dataset_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    # Save confusion matrix plot as a file and log it to MLflow
    cm_file_path = f'confusion_matrix_{dataset_name}.png'
    plt.savefig(cm_file_path)
    mlflow.log_artifact(cm_file_path)
    plt.close()


def check_quality_gate(report: dict, min_accuracy: float) -> None:
    """Raise if the model's accuracy is below the minimum required to register it."""
    accuracy = report.get('accuracy')
    if accuracy is None or accuracy < min_accuracy:
        raise ValueError(
            f"Model accuracy {accuracy} is below the required minimum {min_accuracy}; "
            "refusing to register this model."
        )
    logger.debug('Quality gate passed: accuracy %.4f >= %.4f', accuracy, min_accuracy)


def save_metrics(report: dict, file_path: str) -> None:
    """Save headline classification metrics as JSON so DVC can track them (`dvc metrics diff`)."""
    try:
        macro_avg = report.get('macro avg', {})
        weighted_avg = report.get('weighted avg', {})
        metrics = {
            'accuracy': report.get('accuracy'),
            'macro_avg_precision': macro_avg.get('precision'),
            'macro_avg_recall': macro_avg.get('recall'),
            'macro_avg_f1-score': macro_avg.get('f1-score'),
            'weighted_avg_precision': weighted_avg.get('precision'),
            'weighted_avg_recall': weighted_avg.get('recall'),
            'weighted_avg_f1-score': weighted_avg.get('f1-score'),
            'negative_recall': report.get('-1', {}).get('recall'),
            'neutral_recall': report.get('0', {}).get('recall'),
            'positive_recall': report.get('1', {}).get('recall'),
        }
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as file:
            json.dump(metrics, file, indent=4)
        logger.debug('Metrics saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving metrics: %s', e)
        raise


def save_confusion_matrix_data(y_test: np.ndarray, y_pred: np.ndarray, file_path: str) -> None:
    """Save actual/predicted label pairs as CSV for DVC's built-in confusion-matrix plot template."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        pd.DataFrame({'actual': y_test, 'predicted': y_pred}).to_csv(file_path, index=False)
        logger.debug('Confusion matrix plot data saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving confusion matrix plot data: %s', e)
        raise


def save_calibration_metrics(model, X_test: np.ndarray, y_test: np.ndarray, file_path: str) -> None:
    """Save multiclass Brier score so calibration regressions are visible in DVC metrics."""
    try:
        probabilities = model.predict_proba(X_test)
        classes = sorted(np.unique(y_test))
        y_true_one_hot = np.zeros((len(y_test), len(classes)))
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        for row_idx, label in enumerate(y_test):
            y_true_one_hot[row_idx, class_to_idx[label]] = 1
        brier = np.mean([
            brier_score_loss(y_true_one_hot[:, idx], probabilities[:, idx])
            for idx in range(len(classes))
        ])
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as file:
            json.dump({'brier_score': float(brier)}, file, indent=4)
        logger.debug('Calibration metrics saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving calibration metrics: %s', e)
        raise


def save_model_info(run_id: str, model_path: str, file_path: str) -> None:
    """Save the model run ID and path to a JSON file."""
    try:
        # Create a dictionary with the info you want to save
        model_info = {
            'run_id': run_id,
            'model_path': model_path
        }
        # Save the dictionary as a JSON file
        with open(file_path, 'w') as file:
            json.dump(model_info, file, indent=4)
        logger.debug('Model info saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the model info: %s', e)
        raise


def main():
    # Load parameters from YAML file
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    params = load_params(os.path.join(root_dir, 'params.yaml'))
    min_accuracy = params['model_evaluation']['min_accuracy']

    # Tracking server URI can be overridden without a code change (e.g. pointing CI at a
    # different MLflow instance than a developer's local one); params.yaml holds the default.
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', params['mlflow']['tracking_uri']))
    mlflow.set_experiment('dvc-pipeline-runs')

    with mlflow.start_run() as run:
        try:
            # Log parameters
            for key, value in params.items():
                mlflow.log_param(key, value)

            # Load model and vectorizer
            model = load_model(os.path.join(root_dir, 'lgbm_model.pkl'))
            vectorizer = load_vectorizer(os.path.join(root_dir, 'tfidf_vectorizer.pkl'))

            # Load test data for signature inference
            test_data = load_data(os.path.join(root_dir, 'data/interim/test_processed.csv'))

            # Prepare test data
            X_test_tfidf = vectorizer.transform(test_data['clean_comment'].values)
            y_test = test_data['category'].values

            # Create a DataFrame for signature inference (using first few rows as an example)
            input_example = pd.DataFrame(
                X_test_tfidf.toarray()[:5], columns=vectorizer.get_feature_names_out()
            )  # <--- Added for signature

            # Infer the signature
            signature = infer_signature(input_example, model.predict(X_test_tfidf[:5]))  # <--- Added for signature

            # Log model with signature
            mlflow.sklearn.log_model(
                model,
                "lgbm_model",
                signature=signature,  # <--- Added for signature
                input_example=input_example  # <--- Added input example
            )

            # Evaluate model and get metrics
            report, cm, y_pred = evaluate_model(model, X_test_tfidf, y_test)

            # Write metrics/plot data DVC tracks as pipeline outputs, so `dvc metrics diff`
            # and `dvc plots diff` show model-quality changes directly in git, without
            # needing to open MLflow.
            save_metrics(report, os.path.join(root_dir, 'reports', 'metrics.json'))
            save_confusion_matrix_data(y_test, y_pred, os.path.join(root_dir, 'reports', 'confusion_matrix_data.csv'))
            save_calibration_metrics(model, X_test_tfidf, y_test, os.path.join(root_dir, 'reports', 'calibration_metrics.json'))

            # Quality gate: don't hand a regressed model to register_model.py.
            # This deliberately runs before save_model_info() so a model that fails
            # the gate never gets an experiment_info.json for the registration stage
            # to pick up.
            check_quality_gate(report, min_accuracy)

            # Save model info
            # artifact_uri = mlflow.get_artifact_uri()
            model_path = "lgbm_model"
            save_model_info(run.info.run_id, model_path, 'experiment_info.json')

            # Log the vectorizer as an artifact
            mlflow.log_artifact(os.path.join(root_dir, 'tfidf_vectorizer.pkl'))

            # Log classification report metrics for the test data
            for label, metrics in report.items():
                if isinstance(metrics, dict):
                    mlflow.log_metrics({
                        f"test_{label}_precision": metrics['precision'],
                        f"test_{label}_recall": metrics['recall'],
                        f"test_{label}_f1-score": metrics['f1-score']
                    })

            # Log confusion matrix
            log_confusion_matrix(cm, "Test Data")

            # Add important tags
            mlflow.set_tag("model_type", "LightGBM")
            mlflow.set_tag("task", "Sentiment Analysis")
            mlflow.set_tag("dataset", "YouTube Comments")

        except Exception as e:
            logger.error(f"Failed to complete model evaluation: {e}")
            print(f"Error: {e}")
            sys.exit(1)


if __name__ == '__main__':
    main()
