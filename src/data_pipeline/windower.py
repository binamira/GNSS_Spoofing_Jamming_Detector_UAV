"""
src/data_pipeline/windower.py

Responsibility: convert the engineered master DataFrame into windowed
numpy arrays ready to feed into the model.

Inputs  : engineered DataFrame from features/engineer.py
Outputs : three numpy arrays saved to data/processed/
            X.npy  — shape (N_windows, WINDOW_SIZE, N_FEATURES)  float32
            y.npy  — shape (N_windows,)                           int64
            meta.npy — shape (N_windows, 2) — [flight_id, start_row] int64
                       used for debugging and error analysis

Pipeline position
-----------------
loader → merger → engineer → windower → splitter → scaler → model

Key design decisions
--------------------
1. Windows never cross flight boundaries.
   A window starting in flight 2 row 48 and ending in flight 3 row 2
   would mix two completely different flights — the rolling features
   would be meaningless and the label could be wrong.
   Enforced by processing each flight_id separately.

2. Label = majority class within the window.
   For pure-class flights (all rows same label) this always equals
   the flight's class. For any future mixed-label flight it picks
   the most common label in the window rather than just the last row.

3. Windows with any NaN in feature columns are dropped silently.
   These appear at the start of each flight from rolling std warmup
   but engineer.py already removes them, so in practice zero windows
   are dropped here.

4. Output is float32 (not float64).
   PyTorch default tensor type is float32. Saving as float32 halves
   memory usage with no loss of meaningful precision for this data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

# ── Constants ──────────────────────────────────────────────────────────────────

WINDOW_SIZE  = 50    # rows — 10 seconds at 5 Hz
STEP_SIZE    = 10    # rows — 2 second stride between windows

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / 'data' / 'processed'


# ── Core windowing function ────────────────────────────────────────────────────

def build_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = WINDOW_SIZE,
    step_size:   int = STEP_SIZE,
    label_col:   str = 'label_int',
    verbose:     bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Slide a window of length window_size over each flight in df,
    stepping by step_size rows between windows.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered master DataFrame from engineer.py.
        Must contain: feature_cols, label_int, flight_id columns.

    feature_cols : list[str]
        Ordered list of columns to use as model input features.
        Must be the output of engineer.get_feature_columns().
        Order matters — must be identical at inference time.

    window_size : int
        Number of consecutive rows per window (= T in [N, T, F]).
        Default: 50 rows = 10 seconds at 5 Hz.

    step_size : int
        Number of rows to advance between windows.
        Default: 10 rows = 2 seconds at 5 Hz.
        Smaller = more windows but more overlap between samples.

    label_col : str
        Column containing integer class labels (0=benign, 1=spoofing, 2=jamming).

    verbose : bool
        Print window count per flight and overall summary.

    Returns
    -------
    X    : np.ndarray  shape (N_windows, window_size, n_features)  float32
           The model input tensor.

    y    : np.ndarray  shape (N_windows,)  int64
           Integer class label for each window.

    meta : np.ndarray  shape (N_windows, 2)  int64
           Columns: [flight_id, start_row_index]
           Used for error analysis — lets you trace any window back
           to the exact flight and position in the original DataFrame.

    Raises
    ------
    ValueError
        If any feature column is missing from df.
    ValueError
        If window_size > rows in a flight (flight too short to window).
    """

    # ── Validate feature columns ───────────────────────────────────────────────
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f'Feature columns missing from DataFrame: {missing}\n'
            f'Available columns: {list(df.columns)}'
        )

    if label_col not in df.columns:
        raise ValueError(
            f'Label column "{label_col}" not found in DataFrame.\n'
            f'Run engineer.py before windower.py.'
        )

    # ── Process each flight separately ────────────────────────────────────────
    all_X    = []
    all_y    = []
    all_meta = []

    flight_ids = sorted(df['flight_id'].unique())

    for fid in flight_ids:
        flight = df[df['flight_id'] == fid].reset_index(drop=True)
        n_rows = len(flight)

        # Extract feature matrix and label vector for this flight
        X_flight = flight[feature_cols].values.astype(np.float32)
        y_flight = flight[label_col].values.astype(np.int64)

        # Check flight is long enough to produce at least one window
        if n_rows < window_size:
            if verbose:
                print(f'  [windower] Warning: flight_id={fid} has only {n_rows} rows '
                      f'(need {window_size}) — skipping.')
            continue

        # Check for NaNs — these should have been removed by engineer.py
        nan_count = np.isnan(X_flight).sum()
        if nan_count > 0:
            if verbose:
                print(f'  [windower] Warning: flight_id={fid} has {nan_count} NaN '
                      f'values in features. Dropping affected windows.')

        # Slide the window
        flight_X    = []
        flight_y    = []
        flight_meta = []

        start = 0
        while start + window_size <= n_rows:
            end = start + window_size

            window_X = X_flight[start:end]   # shape (window_size, n_features)
            window_y = y_flight[start:end]    # shape (window_size,)

            # Skip window if it contains any NaN
            if np.isnan(window_X).any():
                start += step_size
                continue

            # Label = majority class in this window
            # For pure-class flights this is always the same value
            label = int(np.bincount(window_y).argmax())

            flight_X.append(window_X)
            flight_y.append(label)
            flight_meta.append([fid, start])

            start += step_size

        n_windows = len(flight_X)
        if verbose:
            label_name = {0: 'benign', 1: 'spoofing', 2: 'jamming'}
            dominant   = label_name.get(
                int(np.bincount(y_flight).argmax()), 'unknown'
            )
            print(f'  [windower] flight_id={fid:2d} ({dominant:8s}): '
                  f'{n_rows} rows → {n_windows} windows')

        all_X.extend(flight_X)
        all_y.extend(flight_y)
        all_meta.extend(flight_meta)

    if not all_X:
        raise ValueError(
            'No windows were produced. Check that flights have enough rows '
            f'(need at least {window_size} rows per flight after engineering).'
        )

    # ── Stack into arrays ──────────────────────────────────────────────────────
    X    = np.stack(all_X,    axis=0).astype(np.float32)  # (N, T, F)
    y    = np.array(all_y,    dtype=np.int64)              # (N,)
    meta = np.array(all_meta, dtype=np.int64)              # (N, 2)

    if verbose:
        print(f'\n[windower] Done.')
        print(f'  X shape     : {X.shape}  (windows × timesteps × features)')
        print(f'  y shape     : {y.shape}')
        print(f'  meta shape  : {meta.shape}')
        print(f'  X dtype     : {X.dtype}')
        print(f'  y dtype     : {y.dtype}')
        print(f'  Memory (X)  : {X.nbytes / 1e6:.2f} MB')
        print(f'\n  Class distribution:')
        label_name = {0: 'benign', 1: 'spoofing', 2: 'jamming'}
        for cls_int, count in enumerate(np.bincount(y)):
            pct = count / len(y) * 100
            print(f'    {label_name.get(cls_int, cls_int):10s} '
                  f'({cls_int}): {count:4d} windows ({pct:.1f}%)')

    return X, y, meta


# ── Save / Load helpers ────────────────────────────────────────────────────────

def save_windows(
    X: np.ndarray,
    y: np.ndarray,
    meta: np.ndarray,
    out_dir: Optional[Path] = None,
    prefix: str = '',
    verbose: bool = True,
) -> None:
    """
    Save X, y, and meta arrays to data/processed/ as .npy files.

    File naming:
        X.npy, y.npy, meta.npy          (default, no prefix)
        train_X.npy, train_y.npy ...    (prefix='train_')

    Parameters
    ----------
    prefix : str
        Optional prefix for filenames. Use 'train_', 'val_', 'test_'
        after splitting, or '' for the full unsplit dataset.
    """
    out_dir = Path(out_dir) if out_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / f'{prefix}X.npy',    X)
    np.save(out_dir / f'{prefix}y.npy',    y)
    np.save(out_dir / f'{prefix}meta.npy', meta)

    if verbose:
        print(f'[windower] Saved to {out_dir}:')
        print(f'  {prefix}X.npy    {X.shape}   {X.nbytes/1e6:.2f} MB')
        print(f'  {prefix}y.npy    {y.shape}')
        print(f'  {prefix}meta.npy {meta.shape}')


def load_windows(
    prefix: str = '',
    out_dir: Optional[Path] = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load previously saved X, y, meta arrays from data/processed/.
    Use this on repeated runs to skip re-building windows.

    Parameters
    ----------
    prefix : str
        Must match the prefix used when save_windows() was called.
        Use '' for full dataset, 'train_'/'val_'/'test_' for splits.
    """
    out_dir  = Path(out_dir) if out_dir else PROCESSED_DIR

    X_path    = out_dir / f'{prefix}X.npy'
    y_path    = out_dir / f'{prefix}y.npy'
    meta_path = out_dir / f'{prefix}meta.npy'

    for p in [X_path, y_path, meta_path]:
        if not p.exists():
            raise FileNotFoundError(
                f'Window file not found: {p}\n'
                f'Run build_windows() + save_windows() first.'
            )

    X    = np.load(X_path)
    y    = np.load(y_path)
    meta = np.load(meta_path)

    if verbose:
        print(f'[windower] Loaded from {out_dir}:')
        print(f'  X    {X.shape}  {X.dtype}')
        print(f'  y    {y.shape}  {y.dtype}')
        print(f'  meta {meta.shape}')

    return X, y, meta


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from data_pipeline.loader  import load_all_classes
    from data_pipeline.merger  import build_master
    from features.engineer     import engineer_features, get_feature_columns

    DATA_ROOT = Path(__file__).resolve().parent.parent.parent / 'data' / 'raw'
    TOPIC     = 'estimator_innovations_0'

    print('Running full pipeline: loader → merger → engineer → windower\n')

    dfs    = load_all_classes(DATA_ROOT, TOPIC, verbose=False)
    master = build_master(dfs, save=False, topic_name=TOPIC, verbose=False)
    df_eng = engineer_features(master, verbose=False)
    fc     = get_feature_columns(df_eng)

    X, y, meta = build_windows(df_eng, fc, verbose=True)

    save_windows(X, y, meta, verbose=True)

    print('\n=== SAMPLE WINDOW (window index 0) ===')
    print(f'  Label     : {y[0]}')
    print(f'  flight_id : {meta[0, 0]}')
    print(f'  start_row : {meta[0, 1]}')
    print(f'  X[0] first row  : {X[0, 0, :5].round(4)}  (first 5 features)')
    print(f'  X[0] last row   : {X[0, -1, :5].round(4)}')