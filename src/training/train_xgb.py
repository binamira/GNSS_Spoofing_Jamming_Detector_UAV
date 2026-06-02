"""
src/training/train_xgboost.py

Complete training, evaluation, and results saving for XGBoost
GNSS attack detector.

Workflow
--------
1. Load scaled splits from data/processed/
2. Load feature column names from data/processed/feature_columns.json
3. Aggregate windows (N,50,22) → (N,66) flat feature vectors
4. Compute per-sample weights for class imbalance
5. Train XGBoost with early stopping on validation log-loss
6. Evaluate on test set — overall F1, accuracy, per-class metrics
7. Print feature importances — validates EDA findings
8. Save model, feature cols, metrics, config to saved_models/runs/

Usage
-----
Run from project root:
    python src/training/train_xgboost.py

Compare with neural network results:
    LSTM   : saved_models/runs/lstm_w50_lr1e-3/metrics.json
    TCN    : saved_models/runs/tcn_w50_lr1e-3/metrics.json
    XGBoost: saved_models/runs/xgboost/metrics.json
"""

import json
import time
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, accuracy_score,
    classification_report,
)
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from models.xgb_model import (
    aggregate_windows,
    compute_sample_weights,
    build_xgboost,
    train_xgboost,
    get_feature_importances,
    save_xgboost,
)

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # Data paths
    'processed_dir'    : str(PROJECT_ROOT / 'data' / 'processed'),
    'feature_cols_path': str(PROJECT_ROOT / 'data' / 'processed' / 'feature_columns.json'),

    # XGBoost hyperparameters
    'xgb_params': {
        'n_estimators'     : 300,
        'max_depth'        : 4,
        'learning_rate'    : 0.05,
        'subsample'        : 0.8,
        'colsample_bytree' : 0.8,
        'min_child_weight' : 3,
        'gamma'            : 0.1,
        'reg_alpha'        : 0.1,
        'reg_lambda'       : 1.0,
        'objective'        : 'multi:softprob',
        'num_class'        : 3,
        'eval_metric'      : 'mlogloss',
        'use_label_encoder': False,
        'random_state'     : 42,
        'n_jobs'           : -1,
        'verbosity'        : 0,
    },

    # Early stopping
    'early_stopping_rounds': 20,

    # Output
    'run_name' : 'xgboost',
    'runs_dir' : str(PROJECT_ROOT / 'saved_models' / 'runs'),

    # Labels
    'label_names': ['benign', 'spoofing', 'jamming'],

    # Feature importance — how many top features to print and save
    'top_n_features': 15,
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(config: dict) -> tuple:
    """
    Load scaled numpy splits and feature columns.
    Aggregate windows to flat feature vectors for XGBoost.

    Returns
    -------
    X_train_agg, y_train, X_val_agg, y_val, X_test_agg, y_test,
    class_weights, sample_weights, agg_cols
    """
    processed = Path(config['processed_dir'])

    # Load splits
    X_train = np.load(processed / 'train_X.npy')
    y_train = np.load(processed / 'train_y.npy')
    X_val   = np.load(processed / 'val_X.npy')
    y_val   = np.load(processed / 'val_y.npy')
    X_test  = np.load(processed / 'test_X.npy')
    y_test  = np.load(processed / 'test_y.npy')
    class_weights = np.load(processed / 'class_weights.npy')

    # Load feature column names
    with open(config['feature_cols_path']) as f:
        feature_cols = json.load(f)

    print(f'[train_xgb] Data loaded:')
    print(f'  Train : X={X_train.shape}  y classes={np.bincount(y_train).tolist()}')
    print(f'  Val   : X={X_val.shape}    y classes={np.bincount(y_val).tolist()}')
    print(f'  Test  : X={X_test.shape}   y classes={np.bincount(y_test).tolist()}')
    print(f'  class_weights: {class_weights.round(4).tolist()}')

    # Aggregate windows to flat feature vectors
    print(f'\n[train_xgb] Aggregating windows...')
    X_train_agg, agg_cols = aggregate_windows(X_train, feature_cols, verbose=True)
    X_val_agg,   _        = aggregate_windows(X_val,   feature_cols, verbose=False)
    X_test_agg,  _        = aggregate_windows(X_test,  feature_cols, verbose=False)

    # Compute per-sample weights from class weights
    sample_weights = compute_sample_weights(y_train, class_weights)

    return (X_train_agg, y_train,
            X_val_agg,   y_val,
            X_test_agg,  y_test,
            class_weights, sample_weights, agg_cols)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    model,
    X:           np.ndarray,
    y:           np.ndarray,
    label_names: list,
    split_name:  str = 'test',
    verbose:     bool = True,
) -> dict:
    """
    Evaluate fitted XGBoost on a split. Returns full metrics dict.

    Parameters
    ----------
    model      : fitted XGBClassifier
    X          : (N, 66)  aggregated feature matrix
    y          : (N,)     true integer labels
    label_names: list     class names for readable output
    split_name : str      'train', 'val', or 'test' — for printing
    verbose    : bool

    Returns
    -------
    dict with overall_f1, accuracy, per_class, confusion_matrix
    """
    preds = model.predict(X)
    probs = model.predict_proba(X)

    overall_f1 = f1_score(y, preds, average='macro', zero_division=0)
    accuracy   = accuracy_score(y, preds)
    f1s        = f1_score(y, preds, average=None, labels=[0,1,2], zero_division=0)
    precisions = precision_score(y, preds, average=None, labels=[0,1,2], zero_division=0)
    recalls    = recall_score(y, preds, average=None, labels=[0,1,2], zero_division=0)
    conf_mat   = confusion_matrix(y, preds, labels=[0,1,2])

    per_class = {}
    for i, name in enumerate(label_names):
        per_class[name] = {
            'precision': round(float(precisions[i]), 4),
            'recall'   : round(float(recalls[i]),    4),
            'f1'       : round(float(f1s[i]),        4),
        }

    if verbose:
        print(f'\n  {split_name.upper()} RESULTS:')
        print(f'  Overall macro F1 : {overall_f1:.4f}')
        print(f'  Overall accuracy : {accuracy:.4f}  ({accuracy*100:.1f}%)')
        print(f'\n  Per-class:')
        for name, m in per_class.items():
            print(f'    {name:<10}: precision={m["precision"]:.4f}  '
                  f'recall={m["recall"]:.4f}  f1={m["f1"]:.4f}')
        print(f'\n  Confusion matrix (rows=true, cols=predicted):')
        print(f'  Labels: {label_names}')
        for i, row in enumerate(conf_mat):
            print(f'  {label_names[i]:<10}: {row.tolist()}')

    return {
        'overall_f1'      : round(float(overall_f1), 4),
        'accuracy'        : round(float(accuracy),   4),
        'per_class'       : per_class,
        'confusion_matrix': conf_mat.tolist(),
    }


# ── Main training function ────────────────────────────────────────────────────

def train(config: dict = CONFIG) -> dict:
    """
    Full XGBoost training and evaluation pipeline.

    Steps:
        1. Load and aggregate data
        2. Build model with config hyperparameters
        3. Train with early stopping on val log-loss
        4. Evaluate on val and test sets
        5. Print and save feature importances
        6. Save model, metrics, config

    Returns
    -------
    dict  test metrics
    """
    print(f'\n{"="*60}')
    print(f'  XGBoost GNSS Attack Detector')
    print(f'{"="*60}')

    start_time = time.time()

    # ── Load data ─────────────────────────────────────────────────────────────
    (X_train, y_train,
     X_val,   y_val,
     X_test,  y_test,
     class_weights, sample_weights, agg_cols) = load_data(config)

    # ── Output directory ──────────────────────────────────────────────────────
    run_dir = Path(config['runs_dir']) / config['run_name']
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n[train_xgb] Run directory: {run_dir}')

    # ── Build model ───────────────────────────────────────────────────────────
    print(f'\n[train_xgb] Building XGBoost model...')
    print(f'  Hyperparameters:')
    for k, v in config['xgb_params'].items():
        if k not in ('objective', 'eval_metric', 'use_label_encoder',
                     'random_state', 'n_jobs', 'verbosity', 'num_class'):
            print(f'    {k:<22}: {v}')

    model = build_xgboost(config['xgb_params'])

    # ── Train ─────────────────────────────────────────────────────────────────
    model = train_xgboost(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        sample_weights=sample_weights,
        verbose=True,
    )

    train_time = time.time() - start_time
    print(f'\n[train_xgb] Training completed in {train_time:.1f}s')

    # ── Evaluate on validation set ────────────────────────────────────────────
    print(f'\n[train_xgb] Validation evaluation:')
    val_metrics = evaluate(
        model, X_val, y_val,
        config['label_names'],
        split_name='val',
        verbose=True,
    )

    # ── Evaluate on test set ──────────────────────────────────────────────────
    print(f'\n[train_xgb] Test evaluation:')
    test_metrics = evaluate(
        model, X_test, y_test,
        config['label_names'],
        split_name='test',
        verbose=True,
    )

    # ── Feature importances ───────────────────────────────────────────────────
    print(f'\n[train_xgb] Feature importances:')
    importances = get_feature_importances(
        model, agg_cols,
        top_n=config['top_n_features'],
        verbose=True,
    )

    # ── Save model ────────────────────────────────────────────────────────────
    save_xgboost(model, agg_cols, run_dir, verbose=True)

    # ── Save metrics.json ─────────────────────────────────────────────────────
    metrics_out = {
        'model'            : 'XGBoost',
        'best_iteration'   : int(model.best_iteration),
        'best_val_score'   : float(model.best_score),
        'train_time_s'     : round(train_time, 2),
        'val_metrics'      : val_metrics,
        'test_metrics'     : test_metrics,
        'top_features'     : dict(list(importances.items())[:config['top_n_features']]),
        'config'           : {
            k: v for k, v in config.items()
            if k != 'processed_dir'
        },
    }

    metrics_path = run_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print(f'\n[train_xgb] Metrics saved → {metrics_path}')

    # ── Save config snapshot ──────────────────────────────────────────────────
    config_path = run_dir / 'config_snapshot.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2, default=str)
    print(f'[train_xgb] Config saved  → {config_path}')

    # ── Final comparison summary ───────────────────────────────────────────────
    print(f'\n{"="*60}')
    print(f'  SUMMARY — XGBoost')
    print(f'{"="*60}')
    print(f'  Training time  : {train_time:.1f}s')
    print(f'  Best iteration : {model.best_iteration}')
    print(f'  Val  F1        : {val_metrics["overall_f1"]:.4f}')
    print(f'  Val  Accuracy  : {val_metrics["accuracy"]:.4f}')
    print(f'  Test F1        : {test_metrics["overall_f1"]:.4f}')
    print(f'  Test Accuracy  : {test_metrics["accuracy"]:.4f}')
    print(f'\n  Spoofing recall (test): '
          f'{test_metrics["per_class"]["spoofing"]["recall"]:.4f}')
    print(f'  Jamming  recall (test): '
          f'{test_metrics["per_class"]["jamming"]["recall"]:.4f}')
    print(f'  Benign   recall (test): '
          f'{test_metrics["per_class"]["benign"]["recall"]:.4f}')
    print(f'\n  Compare with:')
    print(f'    LSTM : saved_models/runs/lstm_w50_lr1e-3/metrics.json')
    print(f'    TCN  : saved_models/runs/tcn_w50_lr1e-3/metrics.json')
    print(f'{"="*60}')

    return test_metrics


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    results = train(CONFIG)