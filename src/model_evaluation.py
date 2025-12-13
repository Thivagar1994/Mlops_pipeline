import os
import numpy as np
import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import logging
import yaml
try:
    from dvclive import Live
    DVCLIVE_AVAILABLE = True
except ImportError:
    Live = None
    DVCLIVE_AVAILABLE = False

# Ensure the "logs" directory exists
log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

# logging configuration
logger = logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'model_evaluation.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.debug('params file not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise

def load_model(file_path: str):
    """Load the trained model from a file."""
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logger.debug('Model loaded from %s', file_path)
        return model
    except FileNotFoundError:
        logger.error('File not found: %s', file_path)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the model: %s', e)
        raise

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        logger.debug('Data loaded from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise

def evaluate_model(clf, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate the model and return the evaluation metrics."""
    try:
        y_pred = clf.predict(X_test)
        y_pred_proba = clf.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        metrics_dict = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'auc': auc
        }
        logger.debug('Model evaluation metrics calculated')
        return metrics_dict
    except Exception as e:
        logger.error('Error during model evaluation: %s', e)
        raise

def save_metrics(metrics: dict, file_path: str) -> None:
    """Save the evaluation metrics to a JSON file."""
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'w') as file:
            json.dump(metrics, file, indent=4)
        logger.debug('Metrics saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the metrics: %s', e)
        raise

def main():
    try:
        # Load params if available, otherwise continue with empty params
        try:
            params = load_params(params_path='params.yaml')
        except FileNotFoundError:
            logger.warning('params.yaml not found — proceeding with empty params')
            params = {}

        # Locate model file either at repo root or inside src/
        repo_root_model = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model.pkl')
        src_model = os.path.join(os.path.dirname(__file__), 'models', 'model.pkl')
        if os.path.exists(repo_root_model):
            model_path = repo_root_model
        elif os.path.exists(src_model):
            model_path = src_model
        else:
            raise FileNotFoundError(f"No model found at {repo_root_model} or {src_model}")

        clf = load_model(model_path)

        # Locate data/processed either at repo root or inside src/
        repo_root_processed = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'processed')
        src_processed = os.path.join(os.path.dirname(__file__), 'data', 'processed')
        if os.path.exists(repo_root_processed):
            processed_path = repo_root_processed
        elif os.path.exists(src_processed):
            processed_path = src_processed
        else:
            raise FileNotFoundError(f"No data/processed directory found at {repo_root_processed} or {src_processed}")

        test_data = load_data(os.path.join(processed_path, 'test_tfidf.csv'))
        
        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values

        metrics = evaluate_model(clf, X_test, y_test)

        # Experiment tracking using dvclive; log the computed metrics (not trivial self-comparisons)
        if DVCLIVE_AVAILABLE:
            try:
                with Live(save_dvc_exp=False) as live:
                    for k, v in metrics.items():
                        live.log_metric(k, v)
                    # Log params only if present and flat
                    if params:
                        try:
                            live.log_params(params)
                        except Exception:
                            logger.debug('Skipping logging params to dvclive; unsupported format')
            except Exception as e:
                logger.warning('dvclive logging failed: %s', e)
        else:
            logger.debug('dvclive not available; skipping experiment logging')
        
        save_metrics(metrics, 'reports/metrics.json')
    except Exception as e:
        logger.error('Failed to complete the model evaluation process: %s', e)
        print(f"Error: {e}")

if __name__ == '__main__':
    main()