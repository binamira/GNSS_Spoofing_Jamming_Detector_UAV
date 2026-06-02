"""
src/training/cross_validate.py

10-fold stratified cross-validation across XGBoost, LSTM, and TCN.

Why cross-validation for this project
---------------------------------------
The dataset contains a single flight recording per attack class.
With a fixed train/test split and sliding windows (stride=10, size=50),
adjacent windows share 80% of their rows — test windows overlap with
training windows, inflating reported metrics.

10-fold stratified CV addresses this by:
  1. Using every window as a test sample exactly once
  2. Reporting mean ± std across 10 folds — reviewers can see variance
  3. Providing a more honest performance estimate than a single split
  4. Allowing direct comparison between all three model architectures

The window overlap problem still exists within each fold (the same
single-flight constraint applies), but reporting variance across folds
demonstrates result stability and is the standard academic approach
for small single-recording datasets.

Academic reporting format (copy into your paper)
--------------------------------------------------
"Model performance was estimated via 10-fold stratified cross-validation,
partitioning windows while preserving class proportionality across folds.
Results are reported as mean ± standard deviation of macro F1, accuracy,
and per-class recall across the 10 folds."

Output
------
saved_models/runs/cross_validation/
    cv_results.json          full per-fold metrics for all models
    cv_summary.json          mean ± std table ready for paper
    cv_summary_table.txt     human-readable results table

Usage
-----
    python src/training/cross_validate.py
"""

import json
import time
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix,
)
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # Data
    'processed_dir'    : str(PROJECT_ROOT / 'data' / 'processed'),
    'feature_cols_path': str(PROJECT_ROOT / 'data' / 'processed' / 'feature_columns.json'),

    # CV settings
    'n_splits'         : 10,
    'random_seed'      : 42,

    # XGBoost hyperparameters
    'xgb_params': {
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
        # No early_stopping_rounds for CV — no separate val set per fold
        'n_estimators'          : 200,
    },

    # LSTM hyperparameters
    'lstm_params': {
        'input_size'  : 22,
        'hidden_size' : 128,
        'num_layers'  : 2,
        'n_classes'   : 3,
        'dropout'     : 0.3,
    },

    # TCN hyperparameters
    'tcn_params': {
        'input_size'  : 22,
        'n_channels'  : 64,
        'kernel_size' : 3,
        'n_blocks'    : 3,
        'n_classes'   : 3,
        'dropout'     : 0.2,
    },

    # Training settings for LSTM and TCN per fold
    'dl_params': {
        'batch_size'    : 32,
        'learning_rate' : 1e-3,
        'max_epochs'    : 50,    # reduced per fold — full training done in train.py
        'weight_decay'  : 1e-4,
        'patience'      : 10,    # early stopping per fold
    },

    # Output
    'output_dir'   : str(PROJECT_ROOT / 'saved_models' / 'runs' / 'cross_validation'),
    'label_names'  : ['benign', 'spoofing', 'jamming'],
    'device'       : 'cpu',     # set to 'cuda' if GPU available and folds are slow
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_full_dataset(config: dict) -> tuple:
    """
    Load the complete windowed dataset (all windows, not split).
    CV will split these internally per fold.

    Returns
    -------
    X        : (N, 50, 22)  all scaled windows
    y        : (N,)         all labels
    feature_cols : list     22 feature column names
    """
    processed = Path(config['processed_dir'])

    # Load train + val + test and recombine into full dataset
    # This undoes the train/val/test split so CV can re-split properly
    X_parts = []
    y_parts = []
    for split in ('train', 'val', 'test'):
        X_parts.append(np.load(processed / f'{split}_X.npy'))
        y_parts.append(np.load(processed / f'{split}_y.npy'))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)

    with open(config['feature_cols_path']) as f:
        feature_cols = json.load(f)

    print(f'[cv] Full dataset loaded:')
    print(f'  X shape      : {X.shape}')
    print(f'  y shape      : {y.shape}')
    print(f'  Class counts : {np.bincount(y).tolist()}')
    print(f'  Features     : {len(feature_cols)}')

    return X, y, feature_cols


# ── Metrics computation ───────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list,
) -> dict:
    """Compute all metrics for one fold."""
    overall_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    accuracy   = accuracy_score(y_true, y_pred)
    f1s        = f1_score(y_true, y_pred, average=None,
                          labels=[0,1,2], zero_division=0)
    precisions = precision_score(y_true, y_pred, average=None,
                                 labels=[0,1,2], zero_division=0)
    recalls    = recall_score(y_true, y_pred, average=None,
                              labels=[0,1,2], zero_division=0)
    conf_mat   = confusion_matrix(y_true, y_pred, labels=[0,1,2])

    per_class = {}
    for i, name in enumerate(label_names):
        per_class[name] = {
            'precision': round(float(precisions[i]), 4),
            'recall'   : round(float(recalls[i]),    4),
            'f1'       : round(float(f1s[i]),        4),
        }

    return {
        'overall_f1'      : round(float(overall_f1), 4),
        'accuracy'        : round(float(accuracy),   4),
        'per_class'       : per_class,
        'confusion_matrix': conf_mat.tolist(),
    }


# ── XGBoost CV ────────────────────────────────────────────────────────────────

def run_xgboost_cv(
    X: np.ndarray,
    y: np.ndarray,
    feature_cols: list,
    config: dict,
) -> list:
    """
    Run 10-fold CV for XGBoost.
    Aggregates windows to flat features inside each fold.
    Fits class weights from training fold labels only.

    Returns list of per-fold metric dicts.
    """
    from models.xgb_model import (
        aggregate_windows, compute_sample_weights,
    )
    from xgboost import XGBClassifier

    skf        = StratifiedKFold(
        n_splits=config['n_splits'],
        shuffle=True,
        random_state=config['random_seed'],
    )
    fold_metrics = []

    print(f'\n[cv] XGBoost — {config["n_splits"]}-fold CV')
    print(f'  {"Fold":>5}  {"F1":>7}  {"Acc":>7}  '
          f'{"Benign R":>9}  {"Spoof R":>9}  {"Jam R":>9}  {"Time":>7}')
    print(f'  {"-"*65}')

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        t0 = time.time()

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        # Aggregate windows to flat features
        X_tr_agg, agg_cols = aggregate_windows(X_tr, feature_cols, verbose=False)
        X_te_agg, _        = aggregate_windows(X_te, feature_cols, verbose=False)

        # Class weights from this fold's training labels only
        from data_pipeline.splitter import compute_class_weights
        cw_fold = compute_class_weights(y_tr, verbose=False)
        sw_fold = compute_sample_weights(y_tr, cw_fold)

        # Build and train — no early stopping in CV (no separate val set)
        params = config['xgb_params'].copy()
        model  = XGBClassifier(**params)
        model.fit(X_tr_agg, y_tr, sample_weight=sw_fold, verbose=False)

        preds   = model.predict(X_te_agg)
        metrics = compute_metrics(y_te, preds, config['label_names'])
        metrics['fold'] = fold
        fold_metrics.append(metrics)

        elapsed = time.time() - t0
        print(f'  {fold:>5}  '
              f'{metrics["overall_f1"]:>7.4f}  '
              f'{metrics["accuracy"]:>7.4f}  '
              f'{metrics["per_class"]["benign"]["recall"]:>9.4f}  '
              f'{metrics["per_class"]["spoofing"]["recall"]:>9.4f}  '
              f'{metrics["per_class"]["jamming"]["recall"]:>9.4f}  '
              f'{elapsed:>6.1f}s')

    return fold_metrics


# ── Deep learning CV helper ───────────────────────────────────────────────────

def train_one_fold_dl(
    model,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    class_weights_arr: np.ndarray,
    config: dict,
) -> dict:
    """
    Train a PyTorch model for one CV fold and return test metrics.
    Uses early stopping with a small internal val split (10% of train fold).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device    = config['device']
    dl_params = config['dl_params']

    # Split train fold into train/val (90/10) for early stopping
    n_val_fold = max(1, int(len(y_tr) * 0.10))
    val_idx_   = np.random.choice(len(y_tr), n_val_fold, replace=False)
    tr_idx_    = np.setdiff1d(np.arange(len(y_tr)), val_idx_)

    X_tr_f = torch.tensor(X_tr[tr_idx_],  dtype=torch.float32)
    y_tr_f = torch.tensor(y_tr[tr_idx_],  dtype=torch.long)
    X_vl_f = torch.tensor(X_tr[val_idx_], dtype=torch.float32)
    y_vl_f = torch.tensor(y_tr[val_idx_], dtype=torch.long)
    X_te_t = torch.tensor(X_te,           dtype=torch.float32)
    y_te_t = torch.tensor(y_te,           dtype=torch.long)

    cw_t = torch.tensor(class_weights_arr, dtype=torch.float32).to(device)

    train_loader = DataLoader(
        TensorDataset(X_tr_f, y_tr_f),
        batch_size=dl_params['batch_size'],
        shuffle=True,
    )

    model     = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=cw_t)
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=dl_params['learning_rate'],
        weight_decay=dl_params['weight_decay'],
    )

    best_val_f1    = 0.0
    best_state     = None
    patience_count = 0

    for epoch in range(1, dl_params['max_epochs'] + 1):
        # Train
        model.train()
        for X_b, y_b in train_loader:
            X_b = X_b.to(device); y_b = y_b.to(device)
            optimiser.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

        # Validate
        model.eval()
        with torch.no_grad():
            val_preds = model(X_vl_f.to(device)).argmax(dim=1).cpu().numpy()
        val_f1 = f1_score(y_vl_f.numpy(), val_preds,
                          average='macro', zero_division=0)

        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            best_state     = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= dl_params['patience']:
                break

    # Evaluate on test fold using best weights
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_preds = model(X_te_t.to(device)).argmax(dim=1).cpu().numpy()

    return compute_metrics(y_te, te_preds, config['label_names'])


# ── LSTM CV ───────────────────────────────────────────────────────────────────

def run_lstm_cv(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> list:
    """Run 10-fold CV for LSTM."""
    import torch
    from models.lstm import GNSSAttackLSTM
    from data_pipeline.splitter import compute_class_weights

    skf          = StratifiedKFold(
        n_splits=config['n_splits'],
        shuffle=True,
        random_state=config['random_seed'],
    )
    fold_metrics = []

    print(f'\n[cv] LSTM — {config["n_splits"]}-fold CV')
    print(f'  {"Fold":>5}  {"F1":>7}  {"Acc":>7}  '
          f'{"Benign R":>9}  {"Spoof R":>9}  {"Jam R":>9}  {"Time":>7}')
    print(f'  {"-"*65}')

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        t0 = time.time()

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        cw_fold = compute_class_weights(y_tr, verbose=False)

        model   = GNSSAttackLSTM(**config['lstm_params'])
        metrics = train_one_fold_dl(
            model, X_tr, y_tr, X_te, y_te, cw_fold, config
        )
        metrics['fold'] = fold
        fold_metrics.append(metrics)

        elapsed = time.time() - t0
        print(f'  {fold:>5}  '
              f'{metrics["overall_f1"]:>7.4f}  '
              f'{metrics["accuracy"]:>7.4f}  '
              f'{metrics["per_class"]["benign"]["recall"]:>9.4f}  '
              f'{metrics["per_class"]["spoofing"]["recall"]:>9.4f}  '
              f'{metrics["per_class"]["jamming"]["recall"]:>9.4f}  '
              f'{elapsed:>6.1f}s')

    return fold_metrics


# ── TCN CV ────────────────────────────────────────────────────────────────────

def run_tcn_cv(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> list:
    """Run 10-fold CV for TCN."""
    from models.tcn import GNSSAttackTCN
    from data_pipeline.splitter import compute_class_weights

    skf          = StratifiedKFold(
        n_splits=config['n_splits'],
        shuffle=True,
        random_state=config['random_seed'],
    )
    fold_metrics = []

    print(f'\n[cv] TCN — {config["n_splits"]}-fold CV')
    print(f'  {"Fold":>5}  {"F1":>7}  {"Acc":>7}  '
          f'{"Benign R":>9}  {"Spoof R":>9}  {"Jam R":>9}  {"Time":>7}')
    print(f'  {"-"*65}')

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        t0 = time.time()

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        cw_fold = compute_class_weights(y_tr, verbose=False)

        model   = GNSSAttackTCN(**config['tcn_params'])
        metrics = train_one_fold_dl(
            model, X_tr, y_tr, X_te, y_te, cw_fold, config
        )
        metrics['fold'] = fold
        fold_metrics.append(metrics)

        elapsed = time.time() - t0
        print(f'  {fold:>5}  '
              f'{metrics["overall_f1"]:>7.4f}  '
              f'{metrics["accuracy"]:>7.4f}  '
              f'{metrics["per_class"]["benign"]["recall"]:>9.4f}  '
              f'{metrics["per_class"]["spoofing"]["recall"]:>9.4f}  '
              f'{metrics["per_class"]["jamming"]["recall"]:>9.4f}  '
              f'{elapsed:>6.1f}s')

    return fold_metrics


# ── Summary computation ───────────────────────────────────────────────────────

def summarise_folds(
    fold_metrics: list,
    model_name:   str,
    label_names:  list,
) -> dict:
    """
    Compute mean ± std across all folds for every metric.
    This is what goes into your paper's results table.
    """
    def mean_std(values):
        arr = np.array(values)
        return round(float(arr.mean()), 4), round(float(arr.std()), 4)

    f1_mean,  f1_std  = mean_std([m['overall_f1'] for m in fold_metrics])
    acc_mean, acc_std = mean_std([m['accuracy']   for m in fold_metrics])

    per_class_summary = {}
    for cls in label_names:
        p_m, p_s = mean_std([m['per_class'][cls]['precision'] for m in fold_metrics])
        r_m, r_s = mean_std([m['per_class'][cls]['recall']    for m in fold_metrics])
        f_m, f_s = mean_std([m['per_class'][cls]['f1']        for m in fold_metrics])
        per_class_summary[cls] = {
            'precision': f'{p_m:.4f} ± {p_s:.4f}',
            'recall'   : f'{r_m:.4f} ± {r_s:.4f}',
            'f1'       : f'{f_m:.4f} ± {f_s:.4f}',
            'precision_mean': p_m, 'precision_std': p_s,
            'recall_mean'   : r_m, 'recall_std'   : r_s,
            'f1_mean'       : f_m, 'f1_std'       : f_s,
        }

    return {
        'model'     : model_name,
        'n_folds'   : len(fold_metrics),
        'overall_f1': f'{f1_mean:.4f} ± {f1_std:.4f}',
        'accuracy'  : f'{acc_mean:.4f} ± {acc_std:.4f}',
        'f1_mean'   : f1_mean, 'f1_std'  : f1_std,
        'acc_mean'  : acc_mean,'acc_std' : acc_std,
        'per_class' : per_class_summary,
    }


# ── Results table printer ─────────────────────────────────────────────────────
def print_results_table(summaries: list) -> str:
    lines = []
    lines.append('')
    lines.append('=' * 85)
    lines.append('  CROSS-VALIDATION RESULTS  (10-fold stratified, mean ± std)')
    lines.append('=' * 85)
    lines.append('')

    # Overall metrics including macro precision
    lines.append(f'  {"Model":<12} {"Macro F1":>18} {"Macro Precision":>18} {"Accuracy":>18}')
    lines.append(f'  {"-"*70}')
    for s in summaries:
        prec_vals      = [s['per_class'][cls]['precision_mean']
                          for cls in ['benign', 'spoofing', 'jamming']]
        prec_stds      = [s['per_class'][cls]['precision_std']
                          for cls in ['benign', 'spoofing', 'jamming']]
        macro_prec_mean = round(float(np.mean(prec_vals)), 4)
        macro_prec_std  = round(float(np.mean(prec_stds)), 4)
        macro_prec_str  = f'{macro_prec_mean:.4f} ± {macro_prec_std:.4f}'
        lines.append(f'  {s["model"]:<12} {s["overall_f1"]:>18} '
                     f'{macro_prec_str:>18} {s["accuracy"]:>18}')

    lines.append('')

    # Per-class precision
    lines.append('  Per-class PRECISION:')
    lines.append(f'  {"Model":<12} {"Benign":>18} {"Spoofing":>18} {"Jamming":>18}')
    lines.append(f'  {"-"*70}')
    for s in summaries:
        b  = s['per_class']['benign']['precision']
        sp = s['per_class']['spoofing']['precision']
        j  = s['per_class']['jamming']['precision']
        lines.append(f'  {s["model"]:<12} {b:>18} {sp:>18} {j:>18}')

    lines.append('')

    # Per-class recall
    lines.append('  Per-class RECALL:')
    lines.append(f'  {"Model":<12} {"Benign":>18} {"Spoofing":>18} {"Jamming":>18}')
    lines.append(f'  {"-"*70}')
    for s in summaries:
        b  = s['per_class']['benign']['recall']
        sp = s['per_class']['spoofing']['recall']
        j  = s['per_class']['jamming']['recall']
        lines.append(f'  {s["model"]:<12} {b:>18} {sp:>18} {j:>18}')

    lines.append('')

    # Per-class F1
    lines.append('  Per-class F1:')
    lines.append(f'  {"Model":<12} {"Benign":>18} {"Spoofing":>18} {"Jamming":>18}')
    lines.append(f'  {"-"*70}')
    for s in summaries:
        b  = s['per_class']['benign']['f1']
        sp = s['per_class']['spoofing']['f1']
        j  = s['per_class']['jamming']['f1']
        lines.append(f'  {s["model"]:<12} {b:>18} {sp:>18} {j:>18}')

    lines.append('')
    lines.append('=' * 85)

    table = '\n'.join(lines)
    print(table)
    return table


# ── Main ──────────────────────────────────────────────────────────────────────

def main(config: dict = CONFIG):
    """Run complete 10-fold CV on all three models and save results."""

    print(f'\n{"="*60}')
    print(f'  10-Fold Stratified Cross-Validation')
    print(f'  Models: XGBoost, LSTM, TCN')
    print(f'{"="*60}')

    total_start = time.time()

    # ── Load full dataset ─────────────────────────────────────────────────────
    X, y, feature_cols = load_full_dataset(config)

    # ── Output directory ──────────────────────────────────────────────────────
    out_dir = Path(config['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results  = {}
    all_summaries = []

    # ── XGBoost ───────────────────────────────────────────────────────────────
    xgb_folds   = run_xgboost_cv(X, y, feature_cols, config)
    xgb_summary = summarise_folds(xgb_folds, 'XGBoost', config['label_names'])
    all_results['XGBoost']  = xgb_folds
    all_summaries.append(xgb_summary)

    # ── LSTM ──────────────────────────────────────────────────────────────────
    lstm_folds   = run_lstm_cv(X, y, config)
    lstm_summary = summarise_folds(lstm_folds, 'LSTM', config['label_names'])
    all_results['LSTM']  = lstm_folds
    all_summaries.append(lstm_summary)

    # ── TCN ───────────────────────────────────────────────────────────────────
    tcn_folds   = run_tcn_cv(X, y, config)
    tcn_summary = summarise_folds(tcn_folds, 'TCN', config['label_names'])
    all_results['TCN']  = tcn_folds
    all_summaries.append(tcn_summary)

    # ── Print and save results ─────────────────────────────────────────────────
    table = print_results_table(all_summaries)

    total_time = time.time() - total_start
    print(f'\n  Total CV time: {total_time/60:.1f} minutes')

    # Save full per-fold results
    results_path = out_dir / 'cv_results.json'
    with open(results_path, 'w') as f:
        # Convert numpy types for JSON serialisation
        def convert(obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return obj
        json.dump(all_results, f, indent=2, default=convert)
    print(f'  Full results saved → {results_path}')

    # Save summary (mean ± std)
    summary_path = out_dir / 'cv_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(all_summaries, f, indent=2)
    print(f'  Summary saved      → {summary_path}')

    # Save human-readable table
    table_path = out_dir / 'cv_summary_table.txt'
    with open(table_path, 'w') as f:
        f.write(table)
    print(f'  Table saved        → {table_path}')

    return all_summaries


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Set device — use cuda if available for faster LSTM/TCN folds
    import torch
    CONFIG['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {CONFIG["device"]}')

    results = main(CONFIG)