"""
src/training/train_tcn.py

Training loop for GNSSAttackTCN.

Identical structure to train.py (LSTM) with two differences:
    1. Imports GNSSAttackTCN instead of GNSSAttackLSTM
    2. CONFIG uses 'tcn_w50_lr1e-3' as run_name

This allows direct comparison between LSTM and TCN by running
both scripts and comparing saved_models/runs/*/metrics.json.

Usage
-----
Run from project root:
    python src/training/train_tcn.py

Compare results:
    LSTM : saved_models/runs/lstm_w50_lr1e-3/metrics.json
    TCN  : saved_models/runs/tcn_w50_lr1e-3/metrics.json
"""

import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, accuracy_score,
)
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from models.tcn import GNSSAttackTCN

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # Data
    'processed_dir'    : str(PROJECT_ROOT / 'data' / 'processed'),
    'feature_cols_path': str(PROJECT_ROOT / 'data' / 'processed' / 'feature_columns.json'),

    # Model architecture
    'input_size'       : 22,
    'n_channels'       : 64,
    'kernel_size'      : 3,
    'n_blocks'         : 3,
    'n_classes'        : 3,
    'dropout'          : 0.2,

    # Training
    'batch_size'       : 32,
    'learning_rate'    : 1e-3,
    'max_epochs'       : 100,
    'early_stop_patience': 15,
    'weight_decay'     : 1e-4,

    # Scheduler
    'scheduler_patience': 7,
    'scheduler_factor'  : 0.5,
    'min_lr'            : 1e-5,

    # Output
    'run_name'         : 'tcn_w50_lr1e-3',
    'runs_dir'         : str(PROJECT_ROOT / 'saved_models' / 'runs'),

    # Device
    'device'           : 'cuda' if torch.cuda.is_available() else 'cpu',

    # Labels
    'label_names'      : ['benign', 'spoofing', 'jamming'],
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_splits(config: dict) -> tuple:
    """Load scaled numpy arrays and convert to PyTorch tensors."""
    processed = Path(config['processed_dir'])

    X_train = np.load(processed / 'train_X.npy')
    y_train = np.load(processed / 'train_y.npy')
    X_val   = np.load(processed / 'val_X.npy')
    y_val   = np.load(processed / 'val_y.npy')
    X_test  = np.load(processed / 'test_X.npy')
    y_test  = np.load(processed / 'test_y.npy')
    class_weights = np.load(processed / 'class_weights.npy')

    print(f'[train_tcn] Data loaded:')
    print(f'  Train : X={X_train.shape}  y={y_train.shape}  '
          f'classes={np.bincount(y_train).tolist()}')
    print(f'  Val   : X={X_val.shape}    y={y_val.shape}    '
          f'classes={np.bincount(y_val).tolist()}')
    print(f'  Test  : X={X_test.shape}   y={y_test.shape}   '
          f'classes={np.bincount(y_test).tolist()}')
    print(f'  Class weights: {class_weights.round(4).tolist()}')

    device = config['device']

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
    y_test_t  = torch.tensor(y_test,  dtype=torch.long)
    weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=config['batch_size'],
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=config['batch_size'],
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=config['batch_size'],
        shuffle=False,
    )

    return train_loader, val_loader, test_loader, weights_t


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    model:       nn.Module,
    loader:      DataLoader,
    criterion:   nn.Module,
    device:      str,
    label_names: list,
) -> dict:
    """Run model on a DataLoader, return loss and per-class metrics."""
    model.eval()
    total_loss = 0.0
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            total_loss += loss.item() * len(y_batch)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y_batch.cpu().numpy().tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    avg_loss   = total_loss / len(all_labels)

    f1s        = f1_score(all_labels, all_preds, average=None,
                          labels=[0,1,2], zero_division=0)
    precisions = precision_score(all_labels, all_preds, average=None,
                                 labels=[0,1,2], zero_division=0)
    recalls    = recall_score(all_labels, all_preds, average=None,
                              labels=[0,1,2], zero_division=0)
    overall_f1 = f1_score(all_labels, all_preds, average='macro',
                          zero_division=0)
    accuracy   = float((all_preds == all_labels).sum()) / len(all_labels)
    conf_mat   = confusion_matrix(all_labels, all_preds, labels=[0,1,2])

    per_class = {}
    for i, name in enumerate(label_names):
        per_class[name] = {
            'precision': round(float(precisions[i]), 4),
            'recall'   : round(float(recalls[i]),    4),
            'f1'       : round(float(f1s[i]),        4),
        }

    return {
        'loss'            : round(avg_loss,     6),
        'overall_f1'      : round(overall_f1,   4),
        'accuracy'        : round(accuracy,     4),
        'per_class'       : per_class,
        'confusion_matrix': conf_mat.tolist(),
        'all_preds'       : all_preds,
        'all_labels'      : all_labels,
    }


# ── Training loop ─────────────────────────────────────────────────────────────

def train(config: dict = CONFIG) -> dict:
    """Full training loop with early stopping and LR scheduling."""
    device = config['device']
    print(f'\n[train_tcn] Device: {device}')
    if device == 'cuda':
        print(f'            GPU   : {torch.cuda.get_device_name(0)}')

    # ── Output directory ──────────────────────────────────────────────────────
    run_dir  = Path(config['runs_dir']) / config['run_name']
    ckpt_dir = run_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f'[train_tcn] Run directory: {run_dir}')

    # ── Load data ─────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_weights = load_splits(config)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = GNSSAttackTCN(
        input_size  = config['input_size'],
        n_channels  = config['n_channels'],
        kernel_size = config['kernel_size'],
        n_blocks    = config['n_blocks'],
        n_classes   = config['n_classes'],
        dropout     = config['dropout'],
    ).to(device)
    print(f'\n[train_tcn] Model:\n{model}')

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode='max',
        patience=config['scheduler_patience'],
        factor=config['scheduler_factor'],
        min_lr=config['min_lr'],
    )

    # ── Training state ────────────────────────────────────────────────────────
    best_val_f1    = 0.0
    best_epoch     = 0
    patience_count = 0
    training_log   = []

    print(f'\n[train_tcn] Starting training — max {config["max_epochs"]} epochs, '
          f'early stop patience={config["early_stop_patience"]}\n')
    print(f'  {"Epoch":>5}  {"Train Loss":>10}  {"Val Loss":>8}  '
          f'{"Val F1":>7}  {"Val Acc":>7}  {"Spoofing Recall":>15}  {"LR":>8}')
    print(f'  {"-"*72}')

    for epoch in range(1, config['max_epochs'] + 1):

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimiser.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()

            # TCN does not suffer from vanishing gradients like LSTM
            # but clipping is still good practice for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimiser.step()
            train_loss += loss.item() * len(y_batch)

        train_loss /= len(train_loader.dataset)

        # ── Validate ──────────────────────────────────────────────────────────
        val_metrics  = evaluate(model, val_loader, criterion,
                                device, config['label_names'])
        val_f1       = val_metrics['overall_f1']
        val_loss     = val_metrics['loss']
        val_acc      = val_metrics['accuracy']
        spoof_recall = val_metrics['per_class']['spoofing']['recall']
        current_lr   = optimiser.param_groups[0]['lr']

        scheduler.step(val_f1)

        epoch_log = {
            'epoch'          : epoch,
            'train_loss'     : round(train_loss, 6),
            'val_loss'       : val_loss,
            'val_f1'         : val_f1,
            'val_accuracy'   : val_acc,
            'spoofing_recall': spoof_recall,
            'lr'             : current_lr,
        }
        training_log.append(epoch_log)

        print(f'  {epoch:>5}  {train_loss:>10.6f}  {val_loss:>8.6f}  '
              f'{val_f1:>7.4f}  {val_acc:>7.4f}  '
              f'{spoof_recall:>15.4f}  {current_lr:>8.6f}')

        # ── Save best ─────────────────────────────────────────────────────────
        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            best_epoch     = epoch
            patience_count = 0

            ckpt_path = ckpt_dir / f'epoch={epoch:03d}-val_f1={val_f1:.4f}.pt'
            torch.save({
                'epoch'      : epoch,
                'model_state': model.state_dict(),
                'optim_state': optimiser.state_dict(),
                'val_f1'     : val_f1,
                'config'     : config,
            }, ckpt_path)

            torch.save(model.state_dict(), run_dir / 'best_model.pt')
            print(f'         ↑ New best val_f1={val_f1:.4f} — saved checkpoint')

        else:
            patience_count += 1
            if patience_count >= config['early_stop_patience']:
                print(f'\n[train_tcn] Early stopping at epoch {epoch}. '
                      f'Best val_f1={best_val_f1:.4f} at epoch {best_epoch}.')
                break

    # ── Save training log ─────────────────────────────────────────────────────
    log_path = run_dir / 'training_log.json'
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    print(f'\n[train_tcn] Training log saved → {log_path}')

    # ── Final test evaluation ──────────────────────────────────────────────────
    print(f'\n[train_tcn] Loading best model (epoch {best_epoch}) '
          f'for test evaluation...')
    model.load_state_dict(torch.load(
        run_dir / 'best_model.pt', map_location=device
    ))

    test_metrics = evaluate(
        model, test_loader, criterion, device, config['label_names']
    )

    print(f'\n{"="*55}')
    print(f'  FINAL TEST RESULTS  (TCN)')
    print(f'{"="*55}')
    print(f'  Overall macro F1 : {test_metrics["overall_f1"]:.4f}')
    print(f'  Overall accuracy : {test_metrics["accuracy"]:.4f}  '
          f'({test_metrics["accuracy"]*100:.1f}%)')
    print(f'\n  Per-class results:')
    for cls_name, metrics in test_metrics['per_class'].items():
        print(f'    {cls_name:<10}: '
              f'precision={metrics["precision"]:.4f}  '
              f'recall={metrics["recall"]:.4f}  '
              f'f1={metrics["f1"]:.4f}')
    print(f'\n  Confusion matrix (rows=true, cols=predicted):')
    print(f'  Labels: {config["label_names"]}')
    conf = np.array(test_metrics['confusion_matrix'])
    for i, row in enumerate(conf):
        print(f'  {config["label_names"][i]:<10}: {row.tolist()}')
    print(f'{"="*55}')

    # ── Save metrics.json ─────────────────────────────────────────────────────
    metrics_out = {
        'model'       : 'TCN',
        'best_epoch'  : best_epoch,
        'best_val_f1' : best_val_f1,
        'test_metrics': {
            'overall_f1'      : test_metrics['overall_f1'],
            'accuracy'        : test_metrics['accuracy'],
            'per_class'       : test_metrics['per_class'],
            'confusion_matrix': test_metrics['confusion_matrix'],
        },
        'config': {k: v for k, v in config.items()
                   if k != 'processed_dir'},
    }

    metrics_path = run_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print(f'\n[train_tcn] Metrics saved → {metrics_path}')

    config_path = run_dir / 'config_snapshot.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2, default=str)
    print(f'[train_tcn] Config saved  → {config_path}')

    return test_metrics


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    results = train(CONFIG)