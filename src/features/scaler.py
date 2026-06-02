"""
src/features/scaler.py

Responsibility: fit a StandardScaler on the training split and apply
it to train, val, and test splits.

CRITICAL RULE — fit on training data only.
------------------------------------------
The scaler must learn mean and std from the training windows only.
Fitting on all data (or on val/test) leaks test distribution into
training and inflates evaluation metrics.

What StandardScaler does per feature column
--------------------------------------------
    scaled = (value - mean_train) / std_train

After scaling every feature column has:
    mean  ≈ 0.0
    std   ≈ 1.0

This puts all 22 features on equal footing so the LSTM gradient
updates are not dominated by large-valued features.

Input shape handling
--------------------
X has shape (N, T, F) — windows × timesteps × features.
StandardScaler expects 2D input (n_samples, n_features).
We reshape X to (N×T, F) before fitting, then reshape back to (N, T, F).
The scaler sees every timestep of every window as an independent sample,
which gives a robust estimate of the mean and std for each feature.

Output
------
Overwrites train_X.npy, val_X.npy, test_X.npy with scaled versions.
Saves scaler.joblib to saved_models/registry/ for inference use.
"""

import numpy as np
from pathlib import Path
from typing import Optional

try:
    from sklearn.preprocessing import StandardScaler
    from joblib import dump, load as joblib_load
except ImportError:
    raise ImportError(
        'scikit-learn and joblib are required for the scaler.\n'
        'Install with: pip install scikit-learn joblib'
    )

# ── Constants ──────────────────────────────────────────────────────────────────

PROCESSED_DIR  = Path(__file__).resolve().parent.parent.parent / 'data' / 'processed'
SCALER_SAVE_DIR = Path(__file__).resolve().parent.parent.parent / 'saved_models' / 'registry'


# ── Core scaling function ──────────────────────────────────────────────────────

def fit_and_scale(
    X_train: np.ndarray,
    X_val:   np.ndarray,
    X_test:  np.ndarray,
    feature_cols: Optional[list] = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on X_train, transform all three splits.

    Parameters
    ----------
    X_train : np.ndarray  (N_train, T, F)
    X_val   : np.ndarray  (N_val,   T, F)
    X_test  : np.ndarray  (N_test,  T, F)

    feature_cols : list of str, optional
        Column names in feature order. Used only for the verbose
        before/after comparison table. Pass get_feature_columns()
        output here for a readable report.

    Returns
    -------
    X_train_scaled, X_val_scaled, X_test_scaled : np.ndarray
        Same shapes as inputs, values scaled to mean=0 std=1.

    scaler : StandardScaler
        Fitted scaler. Save this with save_scaler() — it must travel
        with the model weights for correct inference.
    """
    N_train, T, F = X_train.shape

    if verbose:
        print(f'\n[scaler] Fitting StandardScaler on training data...')
        print(f'  X_train shape : {X_train.shape}')
        print(f'  Reshaping to  : ({N_train * T}, {F}) for fitting')

    # ── Reshape to 2D for sklearn ──────────────────────────────────────────────
    # (N, T, F) → (N×T, F)
    X_train_2d = X_train.reshape(-1, F)
    X_val_2d   = X_val.reshape(-1, F)
    X_test_2d  = X_test.reshape(-1, F)

    # ── Fit on training data only ──────────────────────────────────────────────
    scaler = StandardScaler()
    scaler.fit(X_train_2d)

    if verbose:
        print(f'  Scaler fitted on {len(X_train_2d):,} timesteps '
              f'({N_train} windows × {T} timesteps)')

    # ── Print before/after comparison for key features ────────────────────────
    if verbose:
        print(f'\n  Before → After scaling (training set means and stds):')
        print(f'  {"Feature":<35} {"mean_before":>12} {"std_before":>10} '
              f'{"mean_after":>11} {"std_after":>9}')
        print(f'  {"-"*80}')

        X_train_scaled_2d = scaler.transform(X_train_2d)
        names = feature_cols if feature_cols else [f'feature_{i}' for i in range(F)]
        for i, name in enumerate(names):
            mb = X_train_2d[:, i].mean()
            sb = X_train_2d[:, i].std()
            ma = X_train_scaled_2d[:, i].mean()
            sa = X_train_scaled_2d[:, i].std()
            print(f'  {name:<35} {mb:>12.4f} {sb:>10.4f} {ma:>11.4f} {sa:>9.4f}')
    else:
        X_train_scaled_2d = scaler.transform(X_train_2d)

    # ── Transform val and test ─────────────────────────────────────────────────
    X_val_scaled_2d  = scaler.transform(X_val_2d)
    X_test_scaled_2d = scaler.transform(X_test_2d)

    # ── Reshape back to 3D ────────────────────────────────────────────────────
    X_train_scaled = X_train_scaled_2d.reshape(X_train.shape).astype(np.float32)
    X_val_scaled   = X_val_scaled_2d.reshape(X_val.shape).astype(np.float32)
    X_test_scaled  = X_test_scaled_2d.reshape(X_test.shape).astype(np.float32)

    if verbose:
        print(f'\n[scaler] Scaling complete.')
        print(f'  X_train_scaled : {X_train_scaled.shape}  '
              f'mean={X_train_scaled.mean():.4f}  std={X_train_scaled.std():.4f}')
        print(f'  X_val_scaled   : {X_val_scaled.shape}  '
              f'mean={X_val_scaled.mean():.4f}  std={X_val_scaled.std():.4f}')
        print(f'  X_test_scaled  : {X_test_scaled.shape}  '
              f'mean={X_test_scaled.mean():.4f}  std={X_test_scaled.std():.4f}')

        # Val/test means will NOT be exactly 0 — that is expected and correct.
        # The scaler was fit on train only. Val/test have different distributions
        # (different attack classes in this single-flight-per-class setup).
        print(f'\n  Note: val/test means differ from 0 — this is expected.')
        print(f'  The scaler was fit on training data only (correct behaviour).')

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ── Save / Load scaler ────────────────────────────────────────────────────────

def save_scaler(
    scaler: StandardScaler,
    save_dir: Optional[Path] = None,
    filename: str = 'scaler.joblib',
    verbose: bool = True,
) -> Path:
    """
    Save the fitted scaler to saved_models/registry/.

    The scaler MUST be saved alongside the model weights.
    Without it, inference on new data will be unscaled and produce
    wrong predictions with no error message.

    Parameters
    ----------
    save_dir : Path, optional
        Directory to save the scaler. Defaults to saved_models/registry/.

    Returns
    -------
    Path to the saved scaler file.
    """
    save_dir = Path(save_dir) if save_dir else SCALER_SAVE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    out_path = save_dir / filename
    dump(scaler, out_path)

    if verbose:
        print(f'\n[scaler] Saved scaler → {out_path}')
        print(f'  Feature means  (first 3): '
              f'{scaler.mean_[:3].round(4)}')
        print(f'  Feature scales (first 3): '
              f'{scaler.scale_[:3].round(4)}')

    return out_path


def load_scaler(
    save_dir: Optional[Path] = None,
    filename: str = 'scaler.joblib',
    verbose: bool = True,
) -> StandardScaler:
    """
    Load a previously saved scaler from saved_models/registry/.

    Parameters
    ----------
    save_dir : Path, optional
        Directory where scaler was saved.

    Returns
    -------
    Fitted StandardScaler ready to use for inference.
    """
    save_dir = Path(save_dir) if save_dir else SCALER_SAVE_DIR
    path     = save_dir / filename

    if not path.exists():
        raise FileNotFoundError(
            f'Scaler not found: {path}\n'
            f'Run fit_and_scale() + save_scaler() first.'
        )

    scaler = joblib_load(path)

    if verbose:
        print(f'[scaler] Loaded scaler from {path}')
        print(f'  n_features : {scaler.n_features_in_}')

    return scaler


# ── Overwrite split files with scaled versions ────────────────────────────────

def save_scaled_splits(
    X_train: np.ndarray,
    X_val:   np.ndarray,
    X_test:  np.ndarray,
    out_dir: Optional[Path] = None,
    verbose: bool = True,
) -> None:
    """
    Overwrite train_X.npy, val_X.npy, test_X.npy with scaled arrays.
    y arrays are unchanged — labels don't need scaling.

    Call this after fit_and_scale() to persist scaled data to disk.
    """
    out_dir = Path(out_dir) if out_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / 'train_X.npy', X_train)
    np.save(out_dir / 'val_X.npy',   X_val)
    np.save(out_dir / 'test_X.npy',  X_test)

    if verbose:
        print(f'\n[scaler] Scaled arrays saved to {out_dir}:')
        for name, arr in [('train_X', X_train),
                           ('val_X',   X_val),
                           ('test_X',  X_test)]:
            print(f'  {name}.npy  {arr.shape}  '
                  f'mean={arr.mean():.4f}  std={arr.std():.4f}')


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from data_pipeline.loader   import load_all_classes
    from data_pipeline.merger   import build_master
    from data_pipeline.windower import build_windows

    from data_pipeline.splitter import stratified_split, save_splits
    from features.engineer      import engineer_features, get_feature_columns

    DATA_ROOT = Path(__file__).resolve().parent.parent.parent / 'data' / 'raw'
    TOPIC     = 'estimator_innovations_0'

    print('Running full pipeline to test scaler...\n')

    dfs    = load_all_classes(DATA_ROOT, TOPIC, verbose=False)
    master = build_master(dfs, save=False, verbose=False)
    df_eng = engineer_features(master, verbose=False)
    fc     = get_feature_columns(df_eng)

    X, y, meta = build_windows(df_eng, fc, verbose=False)

    (X_train, y_train, X_val, y_val, X_test, y_test,
     meta_train, meta_val, meta_test, class_weights) = stratified_split(
        X, y, meta, verbose=False
    )

    X_train_sc, X_val_sc, X_test_sc, scaler = fit_and_scale(
        X_train, X_val, X_test,
        feature_cols=fc,
        verbose=True,
    )

    save_splits(X_train_sc, y_train, X_val_sc, y_val, X_test_sc, y_test,
                class_weights, verbose=True)
    save_scaler(scaler, verbose=True)

    print('\n=== VERIFICATION ===')
    print(f'Train mean per feature (should be ~0): '
          f'{X_train_sc.reshape(-1, len(fc)).mean(axis=0)[:5].round(3)}')
    print(f'Train std  per feature (should be ~1): '
          f'{X_train_sc.reshape(-1, len(fc)).std(axis=0)[:5].round(3)}')