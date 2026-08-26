# register model

import json
import mlflow
import logging
import os
import sys
import yaml


def _default_tracking_uri() -> str:
    """Read the default MLflow tracking URI from params.yaml (single source of truth)."""
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    with open(os.path.join(root_dir, 'params.yaml'), 'r') as file:
        params = yaml.safe_load(file)
    return params['mlflow']['tracking_uri']


# Set up MLflow tracking URI (overridable so CI/staging can point elsewhere without a code change)
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', _default_tracking_uri()))


# logging configuration
logger = logging.getLogger('model_registration')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_registration_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_model_info(file_path: str) -> dict:
    """Load the model info from a JSON file."""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)
        logger.debug('Model info loaded from %s', file_path)
        return model_info
    except FileNotFoundError:
        logger.error('File not found: %s', file_path)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the model info: %s', e)
        raise

def register_model(model_name: str, model_info: dict):
    """Register the model to the MLflow Model Registry and promote it straight to Production.

    model_evaluation.py's quality gate already refuses to write experiment_info.json for a
    model that didn't clear the minimum accuracy in params.yaml, so by the time this runs the
    model has already earned the right to serve live traffic. archive_existing_versions=True
    moves whatever was previously in Production to Archived, so there's always exactly one
    Production version.
    """
    try:
        model_uri = f"runs:/{model_info['run_id']}/{model_info['model_path']}"

        # Register the model
        model_version = mlflow.register_model(model_uri, model_name)

        # Promote straight to "Production", archiving whatever version held it before
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Production",
            archive_existing_versions=True,
        )

        logger.debug(f'Model {model_name} version {model_version.version} registered and promoted to Production.')
    except Exception as e:
        logger.error('Error during model registration: %s', e)
        raise

def main():
    try:
        model_info_path = 'experiment_info.json'
        model_info = load_model_info(model_info_path)
        
        # model_name = "yt_chrome_plugin_model"
        model_name = "my_model"
        register_model(model_name, model_info)
    except Exception as e:
        logger.error('Failed to complete the model registration process: %s', e)
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()