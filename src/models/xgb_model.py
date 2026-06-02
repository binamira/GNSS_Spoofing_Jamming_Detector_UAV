"""
src/models/xgb_model.py

XGBoost classifier for 3-class UAV GNSS attack detection.
Classes: 0=benign, 1=spoofing, 2=jamming
"""

import numpy as np
import json
from pathlib import Path
from typing import Optional

try:
    from xgboost import XGBClassifier
except ImportError:
    raise ImportError('XGBoost is required.\nInstall with: pip install xgboost')

try:
    from joblib import dump, load as joblib_load
except ImportError:
    raise ImportError('joblib is required.\nInstall with: pip install joblib')

# ── Constants ──────────────────────────────────────────────────────────────────

LABEL_NAMES = ['benign', 'spoofing', 'jamming']

DEFAULT_PARAMS = {
    'n_estimators'          : 300,
    'max_depth'             : 4,
    'learning_rate'         : 0.05,
    'subsample'             : 0.8,
    'colsample_bytree'      : 0.8,
    'min_child_weight'      : 3,
    'gamma'                 : 0.1,
    'reg_alpha'             : 0.1,
    'reg_lambda'            : 1.0,
    'objective'             : 'multi:softprob',
    'num_class'             : 3,
    'eval_metric'           : 'mlogloss',
    'use_label_encoder'     : False,
    'random_state'          : 42,
    'n_jobs'                : -1,
    'verbosity'             : 0,
    'early_stopping_rounds' : 20,
}


# ── Window aggregation ─────────────────────────────────────────────────────────

def aggregate_windows(
    X: np.ndarray,
    feature_cols: list,
    verbose: bool = True,
) -> tuple:
    """
    Convert windowed arrays (N, T, F) to flat feature vectors (N, 3*F).

    For each feature computes temporal mean, std, and max across the window.
    Produces 22*3 = 66 features per window.

    Mean → central tendency of each feature across the window
    Std  → variability (rolling_std collapses to 0 during jamming)
    Max  → peak value (spoofing spike shows in hpos_magnitude_max)
    """
    X_mean = X.mean(axis=1)
    X_std  = X.std(axis=1)
    X_max  = X.max(axis=1)

    X_agg = np.hstack([X_mean, X_std, X_max]).astype(np.float32)

    agg_cols = (
        [f'{c}_mean' for c in feature_cols] +
        [f'{c}_std'  for c in feature_cols] +
        [f'{c}_max'  for c in feature_cols]
    )

    if verbose:
        print(f'[xgboost] Window aggregation:')
        print(f'  Input  : {X.shape}  (windows, timesteps, features)')
        print(f'  Output : {X_agg.shape}  (windows, mean+std+max per feature)')
        print(f'  Features per window: {len(agg_cols)}')

    return X_agg, agg_cols


# ── Sample weight computation ──────────────────────────────────────────────────

def compute_sample_weights(
    y: np.ndarray,
    class_weights: np.ndarray,
) -> np.ndarray:
    """
    Convert class weights array to per-sample weights for XGBoost fit().

    Parameters
    ----------
    y             : (N,)  integer class labels
    class_weights : (3,)  weights from splitter.compute_class_weights()

    Returns
    -------
    np.ndarray  (N,)  float32 weight per sample
    """
    return np.array(
        [float(class_weights[int(label)]) for label in y],
        dtype=np.float32
    )


# ── Model builder ──────────────────────────────────────────────────────────────

def build_xgboost(
    params: Optional[dict] = None,
    early_stopping_rounds: int = 20,
) -> XGBClassifier:
    """
    Instantiate XGBClassifier with default or custom hyperparameters.

    early_stopping_rounds is passed to the constructor (XGBoost 2.x API).

    Parameters
    ----------
    params                : dict, optional  override any DEFAULT_PARAMS key
    early_stopping_rounds : int             stop if val score doesn't improve

    Returns
    -------
    XGBClassifier  (not yet fitted)
    """
    final_params = DEFAULT_PARAMS.copy()
    if params:
        final_params.update(params)
    final_params['early_stopping_rounds'] = early_stopping_rounds
    return XGBClassifier(**final_params)


# ── Training ───────────────────────────────────────────────────────────────────

def train_xgboost(
    model:          XGBClassifier,
    X_train:        np.ndarray,
    y_train:        np.ndarray,
    X_val:          np.ndarray,
    y_val:          np.ndarray,
    sample_weights: np.ndarray,
    verbose:        bool = True,
) -> XGBClassifier:
    """
    Fit XGBoost with early stopping monitored on validation log-loss.

    early_stopping_rounds is already set in the model constructor.
    Do NOT pass it to fit() — that API was removed in XGBoost 2.x.

    Parameters
    ----------
    model          : XGBClassifier from build_xgboost()
    X_train        : (N_train, 66)  aggregated training features
    y_train        : (N_train,)     integer labels
    X_val          : (N_val, 66)    aggregated validation features
    y_val          : (N_val,)       integer labels
    sample_weights : (N_train,)     per-sample weights for imbalance
    verbose        : print progress every 50 rounds

    Returns
    -------
    Fitted XGBClassifier
    """
    if verbose:
        print(f'\n[xgboost] Training...')
        print(f'  X_train : {X_train.shape}  '
              f'y_train classes: {np.bincount(y_train).tolist()}')
        print(f'  X_val   : {X_val.shape}    '
              f'y_val classes  : {np.bincount(y_val).tolist()}')
        print(f'  Early stopping rounds: '
              f'{model.get_params()["early_stopping_rounds"]}')

    model.fit(
        X_train,
        y_train,
        sample_weight = sample_weights,
        eval_set      = [(X_val, y_val)],
        verbose       = 50 if verbose else False,
    )

    if verbose:
        print(f'\n[xgboost] Training complete.')
        print(f'  Best iteration : {model.best_iteration}')
        print(f'  Best val score : {model.best_score:.6f}')

    return model


# ── Feature importances ────────────────────────────────────────────────────────

def get_feature_importances(
    model:    XGBClassifier,
    agg_cols: list,
    top_n:    int  = 15,
    verbose:  bool = True,
) -> dict:
    """
    Extract and rank feature importances by 'gain'.

    Gain = average improvement in loss when a feature is used to split.
    More meaningful than weight (split count) for understanding which
    features actually drive predictions.

    Returns
    -------
    dict  {feature_name: gain_score}  sorted descending
    """
    importances = model.get_booster().get_score(importance_type='gain')

    readable = {}
    for key, val in importances.items():
        idx = int(key.replace('f', ''))
        if idx < len(agg_cols):
            readable[agg_cols[idx]] = round(float(val), 4)

    sorted_imp = dict(sorted(readable.items(),
                             key=lambda x: x[1], reverse=True))

    if verbose:
        print(f'\n[xgboost] Top {top_n} features by gain importance:')
        print(f'  {"Rank":>4}  {"Feature":<45} {"Gain":>10}')
        print(f'  {"-"*62}')
        for rank, (feat, score) in enumerate(
                list(sorted_imp.items())[:top_n], 1):
            print(f'  {rank:>4}  {feat:<45} {score:>10.4f}')

    return sorted_imp


# ── Save / Load ────────────────────────────────────────────────────────────────

def save_xgboost(
    model:    XGBClassifier,
    agg_cols: list,
    save_dir: Path,
    verbose:  bool = True,
) -> None:
    """
    Save fitted model and aggregated feature column names.

    Files:
        xgboost_model.joblib   fitted model
        agg_feature_cols.json  ordered feature names for inference

    Both files must travel together — loading one without the other
    will produce wrong predictions at inference time.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model_path = save_dir / 'xgboost_model.joblib'
    cols_path  = save_dir / 'agg_feature_cols.json'

    dump(model, model_path)
    with open(cols_path, 'w') as f:
        json.dump(agg_cols, f, indent=2)

    if verbose:
        print(f'\n[xgboost] Saved:')
        print(f'  {model_path}')
        print(f'  {cols_path}')


def load_xgboost(
    save_dir: Path,
    verbose:  bool = True,
) -> tuple:
    """
    Load a previously saved XGBoost model and feature column names.

    Returns
    -------
    model    : fitted XGBClassifier
    agg_cols : list of aggregated feature names
    """
    save_dir   = Path(save_dir)
    model_path = save_dir / 'xgboost_model.joblib'
    cols_path  = save_dir / 'agg_feature_cols.json'

    for p in [model_path, cols_path]:
        if not p.exists():
            raise FileNotFoundError(
                f'File not found: {p}\n'
                f'Run save_xgboost() first.'
            )

    model = joblib_load(model_path)
    with open(cols_path) as f:
        agg_cols = json.load(f)

    if verbose:
        print(f'[xgboost] Loaded model from {save_dir}')
        print(f'  Features: {len(agg_cols)}')

    return model, agg_cols


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    print('=== xgb_model.py standalone test ===\n')

    np.random.seed(42)
    N_train, N_val, T, F = 197, 41, 50, 22
    feature_cols = [f'feature_{i}' for i in range(F)]
    cw = np.array([0.8107, 1.5271, 0.8995], dtype=np.float32)

    X_train = np.random.randn(N_train, T, F).astype(np.float32)
    y_train = np.array([0]*81 + [1]*43 + [2]*73)
    X_val   = np.random.randn(N_val, T, F).astype(np.float32)
    y_val   = np.array([0]*17 + [1]*9 + [2]*15)

    X_tr_agg, agg_cols = aggregate_windows(X_train, feature_cols, verbose=True)
    X_v_agg,  _        = aggregate_windows(X_val,   feature_cols, verbose=False)

    sw    = compute_sample_weights(y_train, cw)
    model = build_xgboost(early_stopping_rounds=20)
    model = train_xgboost(model, X_tr_agg, y_train,
                          X_v_agg, y_val, sw, verbose=True)

    get_feature_importances(model, agg_cols, top_n=5, verbose=True)

    preds = model.predict(X_v_agg)
    probs = model.predict_proba(X_v_agg)

    assert preds.shape == (N_val,),   f'Wrong preds shape: {preds.shape}'
    assert probs.shape == (N_val, 3), f'Wrong probs shape: {probs.shape}'

    print(f'\n✓ preds shape : {preds.shape}')
    print(f'✓ probs shape : {probs.shape}')
    print(f'✓ All checks passed.')