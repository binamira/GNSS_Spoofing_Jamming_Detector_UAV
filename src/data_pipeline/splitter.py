"""
src/data_pipeline/splitter.py

Responsibility: split X, y, meta into train / val / test sets using
stratified random window-level splitting.

Split strategy
--------------
With 1 flight per class (benign, spoofing, jamming), a flight-level
split is impossible — you cannot have all 3 classes in train, val,
AND test simultaneously with only 3 flights total.

Solution: stratified window-level split.
For each class independently, shuffle windows randomly and assign:
    70% → train
    15% → val
    15% → test

This guarantees all 3 classes appear in every split with proportional
representation.

Known limitation
----------------
With window_size=50 and step=10, adjacent windows share 40 rows (80%).
After random shuffling, test windows will overlap with training windows
from the same flight. Test metrics therefore constitute an optimistic
upper bound on generalisation performance rather than a true held-out
evaluation.

This limitation is inherent to having a single flight recording per
class and is documented in the project writeup.

Academic statement for paper
------------------------------
"Due to the availability of a single flight recording per attack class,
a stratified window-level split was employed wherein windows were
randomly assigned to train (70%), validation (15%), and test (15%)
partitions while preserving class proportionality. Given a sliding
window stride of 10 rows against a window size of 50 rows, adjacent
windows share up to 80% of their constituent rows. Consequently, test
set metrics constitute an optimistic upper bound on generalisation
performance. A rigorous flight-level evaluation using independent
recordings per class is identified as a priority for future work."

When to switch to flight-level splitting
-----------------------------------------
Once you have 3+ flights per class, use flight_split() instead.
Flight-level splitting is strictly better — it tests generalisation
across different flight conditions with zero window overlap.

Output
------
data/processed/:
    train_X.npy, train_y.npy
    val_X.npy,   val_y.npy
    test_X.npy,  test_y.npy
    class_weights.npy
"""

import numpy as np
from pathlib import Path
from typing import Optional

# ── Constants ──────────────────────────────────────────────────────────────────

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / 'data' / 'processed'

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42


# ── Class weight computation ───────────────────────────────────────────────────

def compute_class_weights(y: np.ndarray, verbose: bool = True) -> np.ndarray:
    """
    Compute inverse-frequency class weights from training labels.

    Formula: weight[c] = total / (n_classes x count[c])

    Upweights minority classes so their misclassifications cost more
    in the loss function.

    Parameters
    ----------
    y : np.ndarray
        Integer labels from the TRAINING split only.
        Never pass val or test labels here.

    Returns
    -------
    np.ndarray  shape (n_classes,)  float32
        Pass to torch.nn.CrossEntropyLoss(weight=class_weights).
    """
    classes    = np.unique(y)
    n_classes  = len(classes)
    total      = len(y)
    weights    = np.zeros(n_classes, dtype=np.float32)
    label_name = {0: 'benign', 1: 'spoofing', 2: 'jamming'}

    if verbose:
        print(f'\n[splitter] Class weights (from training labels):')
        print(f'  {"Class":<12} {"Count":>6} {"Weight":>8}  Interpretation')
        print(f'  {"-"*50}')

    for c in classes:
        count      = (y == c).sum()
        weight     = total / (n_classes * count)
        weights[c] = weight
        if verbose:
            interp = ('minority - upweighted'   if weight > 1.0 else
                      'majority - downweighted' if weight < 1.0 else
                      'balanced')
            name = label_name.get(int(c), str(c))
            print(f'  {name:<12} {count:>6} {weight:>8.4f}  {interp}')

    return weights


# ── Stratified random window-level split ──────────────────────────────────────

def stratified_split(
    X:           np.ndarray,
    y:           np.ndarray,
    meta:        np.ndarray,
    train_ratio: float = TRAIN_RATIO,
    val_ratio:   float = VAL_RATIO,
    seed:        int   = RANDOM_SEED,
    verbose:     bool  = True,
) -> tuple:
    """
    Split X, y, meta into train/val/test using per-class stratification.

    For each class independently:
        1. Collect all window indices belonging to that class
        2. Shuffle with a fixed random seed (reproducible)
        3. Assign first 70% to train, next 15% to val, last 15% to test

    Guarantees balanced class representation in every split.

    Parameters
    ----------
    X    : np.ndarray  (N, T, F)   windowed feature arrays
    y    : np.ndarray  (N,)        integer labels
    meta : np.ndarray  (N, 2)      [flight_id, start_row] per window
    train_ratio : float            fraction for training
    val_ratio   : float            fraction for validation
    seed        : int              random seed for reproducibility

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test,
    meta_train, meta_val, meta_test, class_weights
    """
    test_ratio = 1.0 - train_ratio - val_ratio
    rng        = np.random.default_rng(seed)
    class_ids  = np.unique(y)
    label_name = {0: 'benign', 1: 'spoofing', 2: 'jamming'}

    train_idx = []
    val_idx   = []
    test_idx  = []

    if verbose:
        print(f'\n[splitter] Stratified random split  '
              f'({train_ratio:.0%} / {val_ratio:.0%} / {test_ratio:.0%})  '
              f'seed={seed}')
        print(f'  {"Class":<12} {"Total":>6} {"Train":>6} {"Val":>5} {"Test":>5}')
        print(f'  {"-"*38}')

    for cls in class_ids:
        cls_indices = np.where(y == cls)[0]
        cls_indices = rng.permutation(cls_indices)
        n = len(cls_indices)

        n_train = int(np.floor(n * train_ratio))
        n_val   = int(np.floor(n * val_ratio))
        n_test  = n - n_train - n_val

        train_idx.extend(cls_indices[:n_train].tolist())
        val_idx.extend(  cls_indices[n_train : n_train + n_val].tolist())
        test_idx.extend( cls_indices[n_train + n_val:].tolist())

        if verbose:
            name = label_name.get(int(cls), str(cls))
            print(f'  {name:<12} {n:>6} {n_train:>6} {n_val:>5} {n_test:>5}')

    train_idx = np.array(sorted(train_idx))
    val_idx   = np.array(sorted(val_idx))
    test_idx  = np.array(sorted(test_idx))

    X_train = X[train_idx];  y_train = y[train_idx];  meta_train = meta[train_idx]
    X_val   = X[val_idx];    y_val   = y[val_idx];    meta_val   = meta[val_idx]
    X_test  = X[test_idx];   y_test  = y[test_idx];   meta_test  = meta[test_idx]

    if verbose:
        total = len(y)
        print(f'  {"-"*38}')
        print(f'  {"Total":<12} {total:>6} {len(y_train):>6} '
              f'{len(y_val):>5} {len(y_test):>5}')

        print(f'\n  Class presence per split:')
        all_ok = True
        for name, y_s in [('Train', y_train),
                           ('Val',   y_val),
                           ('Test',  y_test)]:
            classes_present = sorted(np.unique(y_s).tolist())
            ok     = classes_present == [0, 1, 2]
            all_ok = all_ok and ok
            counts = np.bincount(y_s, minlength=3).tolist()
            status = '✓' if ok else '✗ MISSING CLASS'
            print(f'    {name:<6}: {classes_present}  '
                  f'counts={counts}  {status}')

        if not all_ok:
            print('\n  WARNING: a split is missing a class.')

        print(f'\n  Note: window overlap exists between splits due to the')
        print(f'  single-flight-per-class constraint. Test metrics are an')
        print(f'  optimistic upper bound. See docstring for paper statement.')

    class_weights = compute_class_weights(y_train, verbose=verbose)

    return (X_train, y_train, X_val, y_val, X_test, y_test,
            meta_train, meta_val, meta_test, class_weights)


# ── Flight-level split (use when 3+ flights per class) ────────────────────────

def flight_split(
    X:    np.ndarray,
    y:    np.ndarray,
    meta: np.ndarray,
    train_flight_ids: list,
    val_flight_ids:   list,
    test_flight_ids:  list,
    verbose: bool = True,
) -> tuple:
    """
    Split by flight_id. Use when you have multiple flights per class.
    Guarantees zero window overlap — different flights are completely
    separate recordings.

    Parameters
    ----------
    train/val/test_flight_ids : lists of global flight_ids from merger.py

    Example with 3 flights per class (9 total):
        train_flight_ids = [0, 1, 3, 4, 6, 7]
        val_flight_ids   = [2, 5, 8]
        test_flight_ids  = []
    """
    all_ids = train_flight_ids + val_flight_ids + test_flight_ids
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Duplicate flight_ids across splits - data leakage.')

    flight_col = meta[:, 0]
    train_mask = np.isin(flight_col, train_flight_ids)
    val_mask   = np.isin(flight_col, val_flight_ids)
    test_mask  = np.isin(flight_col, test_flight_ids)

    X_train, y_train, meta_train = X[train_mask], y[train_mask], meta[train_mask]
    X_val,   y_val,   meta_val   = X[val_mask],   y[val_mask],   meta[val_mask]
    X_test,  y_test,  meta_test  = X[test_mask],  y[test_mask],  meta[test_mask]

    class_weights = compute_class_weights(y_train, verbose=verbose)

    if verbose:
        total = len(y)
        print(f'\n[splitter] Flight-level split:')
        for name, y_s, fids in [('Train', y_train, train_flight_ids),
                                  ('Val',   y_val,   val_flight_ids),
                                  ('Test',  y_test,  test_flight_ids)]:
            pct = len(y_s) / total * 100
            print(f'  {name}: {len(y_s):>5} windows ({pct:.1f}%)  '
                  f'flights={fids}  '
                  f'classes={sorted(np.unique(y_s).tolist())}')

    return (X_train, y_train, X_val, y_val, X_test, y_test,
            meta_train, meta_val, meta_test, class_weights)


# ── Save / Load ───────────────────────────────────────────────────────────────

def save_splits(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    class_weights: np.ndarray,
    out_dir: Optional[Path] = None,
    verbose: bool = True,
) -> None:
    """
    Save all split arrays and class weights to data/processed/.

    Files created:
        train_X.npy, train_y.npy
        val_X.npy,   val_y.npy
        test_X.npy,  test_y.npy
        class_weights.npy
    """
    out_dir = Path(out_dir) if out_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / 'train_X.npy',       X_train)
    np.save(out_dir / 'train_y.npy',       y_train)
    np.save(out_dir / 'val_X.npy',         X_val)
    np.save(out_dir / 'val_y.npy',         y_val)
    np.save(out_dir / 'test_X.npy',        X_test)
    np.save(out_dir / 'test_y.npy',        y_test)
    np.save(out_dir / 'class_weights.npy', class_weights)

    if verbose:
        print(f'\n[splitter] Saved to {out_dir}:')
        for name, arr in [('train_X', X_train), ('train_y', y_train),
                           ('val_X',   X_val),   ('val_y',   y_val),
                           ('test_X',  X_test),  ('test_y',  y_test)]:
            print(f'  {name}.npy  {arr.shape}')
        print(f'  class_weights.npy  {class_weights.round(4).tolist()}')


def load_splits(
    out_dir: Optional[Path] = None,
    verbose: bool = True,
) -> tuple:
    """
    Load split arrays and class weights from data/processed/.
    Use this on repeated runs to skip re-splitting.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test, class_weights
    """
    out_dir = Path(out_dir) if out_dir else PROCESSED_DIR
    arrays  = {}

    for key in ('train_X', 'train_y', 'val_X', 'val_y',
                'test_X',  'test_y',  'class_weights'):
        path = out_dir / f'{key}.npy'
        if not path.exists():
            raise FileNotFoundError(
                f'File not found: {path}\n'
                f'Run stratified_split() + save_splits() first.'
            )
        arrays[key] = np.load(path)

    if verbose:
        print(f'[splitter] Loaded splits from {out_dir}')
        for split in ('train', 'val', 'test'):
            X = arrays[f'{split}_X']
            y = arrays[f'{split}_y']
            print(f'  {split}: X={X.shape}  y={y.shape}  '
                  f'classes={sorted(np.unique(y).tolist())}')
        print(f'  class_weights: {arrays["class_weights"].round(4).tolist()}')

    return (arrays['train_X'], arrays['train_y'],
            arrays['val_X'],   arrays['val_y'],
            arrays['test_X'],  arrays['test_y'],
            arrays['class_weights'])


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from data_pipeline.loader   import load_all_classes
    from data_pipeline.merger   import build_master
    from data_pipeline.windower import build_windows
    from features.engineer      import engineer_features, get_feature_columns

    DATA_ROOT = Path(__file__).resolve().parent.parent.parent / 'data' / 'raw'
    TOPIC     = 'estimator_innovations_0'

    dfs    = load_all_classes(DATA_ROOT, TOPIC, verbose=False)
    master = build_master(dfs, save=False, verbose=False)
    df_eng = engineer_features(master, verbose=False)
    fc     = get_feature_columns(df_eng)
    X, y, meta = build_windows(df_eng, fc, verbose=False)

    (X_train, y_train, X_val, y_val, X_test, y_test,
     meta_train, meta_val, meta_test, class_weights) = stratified_split(
        X, y, meta, verbose=True
    )

    save_splits(X_train, y_train, X_val, y_val, X_test, y_test,
                class_weights, verbose=True)

    print('\n=== VERIFICATION ===')
    for name, y_s in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        classes = sorted(np.unique(y_s).tolist())
        assert classes == [0, 1, 2], f'{name} missing class: {classes}'
        print(f'  {name}: all 3 classes OK  '
              f'counts={np.bincount(y_s).tolist()}')
    print(f'  class_weights: {class_weights.round(4).tolist()}')
    print('\nAll checks passed.')