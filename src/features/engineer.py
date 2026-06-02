"""
src/features/engineer.py

Feature engineering for estimator_innovations_0.

Inputs  : raw merged DataFrame (output of data_pipeline/merger.py)
Outputs : enriched DataFrame with derived features appended

Call order in pipeline:
    loader → merger → engineer → scaler → windower → splitter

EDA decisions encoded here:
    - Drop: heading (zero discriminative value confirmed visually)
    - Drop: gps_vvel (weak separation, all classes overlap)
    - Keep: gps_hpos[0], gps_hpos[1], gps_hvel[0], gps_hvel[1], baro_vpos
    - Derived: magnitude features, rolling features, rate-of-change features
"""

import numpy as np
import pandas as pd
from typing import Optional

# ── Constants ─────────────────────────────────────────────────────────────────

# Columns confirmed active by EDA — everything else was all-zero or all-NaN
RAW_ACTIVE_COLS = [
    'gps_hvel[0]',
    'gps_hvel[1]',
    'gps_vvel',
    'gps_hpos[0]',
    'gps_hpos[1]',
    'baro_vpos',
    'heading',
]

# Columns dropped after EDA — confirmed zero discriminative value
# heading : identical across all three classes, magnetometer-based, unaffected by GPS attacks
# gps_vvel: all three classes heavily overlap, spoofer did not manipulate vertical velocity
COLS_TO_DROP = ['heading', 'gps_vvel']

# Columns retained as base features after dropping
BASE_COLS = [c for c in RAW_ACTIVE_COLS if c not in COLS_TO_DROP]
# Result: ['gps_hvel[0]', 'gps_hvel[1]', 'gps_hpos[0]', 'gps_hpos[1]', 'baro_vpos']

# Rolling window size in rows
# At 5 Hz, 20 rows = 4 seconds — captures the jamming transition phase observed in EDA
ROLLING_WINDOW = 20

# Meta columns that pass through untouched
META_COLS = ['timestamp', 'time_s', 'label', 'flight_id']


# ── Dead column removal ────────────────────────────────────────────────────────

def drop_dead_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove columns where every non-NaN value is zero, or all values are NaN.
    Applied before any feature engineering so dead columns don't contaminate
    derived features.

    Why: the UAV Attack Dataset has 27/35 columns that are all-zero on this
    platform (optical flow, external vision, drag, etc. are unused).
    """
    dead = []
    for col in df.columns:
        if col in META_COLS:
            continue
        non_null = df[col].dropna()
        if len(non_null) == 0 or (non_null == 0).all():
            dead.append(col)

    if dead:
        print(f'  [engineer] Dropping {len(dead)} dead columns: {dead}')
        df = df.drop(columns=dead)

    return df


def drop_eda_excluded_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns that EDA confirmed carry no discriminative value.
    This is separate from dead-column removal — these columns have signal
    but the signal does not differ across attack classes.

    heading : magnetometer-based, unaffected by GPS attacks,
              all three classes visually identical in EDA time series
    gps_vvel: vertical velocity innovation, all three classes overlapping,
              spoofer did not manipulate vertical velocity in this dataset
    """
    cols_present = [c for c in COLS_TO_DROP if c in df.columns]
    if cols_present:
        print(f'  [engineer] Dropping EDA-excluded columns: {cols_present}')
        df = df.drop(columns=cols_present)
    return df


# ── Group 1: Magnitude features ───────────────────────────────────────────────
# Collapse two-axis components into a single scalar distance from zero.
# Physical meaning: total 2D deviation in position or velocity space.
# Attack signature:
#   hpos_magnitude — grows monotonically during spoofing (drift),
#                    stays elevated with bursts during jamming re-acquisition
#   hvel_magnitude — spikes impulsively during spoofing velocity injection

def add_magnitude_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    hpos_magnitude : sqrt(gps_hpos[0]^2 + gps_hpos[1]^2)
        Units  : metres
        Benign : mean ~0.21 m, max ~1.21 m (from EDA baseline)
        Spoofed: grows unboundedly — single best spoofing scalar indicator
        Jammed : elevated with impulse spikes at re-acquisition moments

    hvel_magnitude : sqrt(gps_hvel[0]^2 + gps_hvel[1]^2)
        Units  : m/s
        Benign : mean ~0.20 m/s, max ~2.02 m/s
        Spoofed: large spike at velocity injection moment (~t=120s in EDA)
        Jammed : elevated during dead-reckoning phase (>150s)
    """
    df = df.copy()

    df['hpos_magnitude'] = np.sqrt(
        df['gps_hpos[0]'] ** 2 + df['gps_hpos[1]'] ** 2
    )

    df['hvel_magnitude'] = np.sqrt(
        df['gps_hvel[0]'] ** 2 + df['gps_hvel[1]'] ** 2
    )

    return df


# ── Group 2: Rolling std features ─────────────────────────────────────────────
# Measures local variability within a sliding window of ROLLING_WINDOW rows.
# At 5 Hz, window=20 rows = 4 seconds of context.
# Attack signature:
#   Benign : stable, non-zero (~0.08 m for hpos)
#   Spoofed: rises as drift accumulates within the window
#   Jammed : collapses toward 0 when GPS freezes (all rows identical)

def add_rolling_std_features(
    df: pd.DataFrame,
    window: int = ROLLING_WINDOW
) -> pd.DataFrame:
    """
    For each base column, compute the rolling standard deviation.

    Named convention: {col}_roll_std
    e.g. gps_hpos[0]_roll_std, hpos_magnitude_roll_std

    Important: computed per flight_id to prevent the rolling window from
    bleeding across two separate flights (a window that spans flight 1 end
    and flight 2 start would produce meaningless statistics).

    The first (window-1) rows of each flight will be NaN — these are dropped
    in the windower, not here.
    """
    df = df.copy()

    # Columns to compute rolling std for
    # Include base cols + magnitude features (computed before this step)
    roll_cols = BASE_COLS.copy()
    if 'hpos_magnitude' in df.columns:
        roll_cols.append('hpos_magnitude')
    if 'hvel_magnitude' in df.columns:
        roll_cols.append('hvel_magnitude')

    # Compute per flight to prevent cross-flight bleed
    if 'flight_id' in df.columns:
        for col in roll_cols:
            df[f'{col}_roll_std'] = (
                df.groupby('flight_id')[col]
                  .transform(lambda x: x.rolling(window, min_periods=window).std())
            )
    else:
        # Single flight fallback
        for col in roll_cols:
            df[f'{col}_roll_std'] = df[col].rolling(window, min_periods=window).std()

    return df


# ── Group 3: Rate-of-change features ──────────────────────────────────────────
# Measures the absolute difference between consecutive rows.
# Physical meaning: how fast the signal is changing step-to-step.
# Attack signature:
#   Benign : small non-zero (gps_hpos ~0.032 m/step from EDA)
#   Spoofed: larger and consistent (drift moves in one direction each step)
#   Jammed : collapses to exactly 0 when GPS output is frozen

def add_rate_of_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each base column, compute abs(x[i] - x[i-1]).

    Named convention: {col}_abs_diff
    e.g. gps_hpos[0]_abs_diff

    Like rolling std, computed per flight_id to prevent cross-flight bleed.
    The first row of each flight is NaN (no previous row to diff against).

    Note: we take the absolute value because the direction of change is already
    encoded in the raw column value. abs_diff captures speed of change only.
    """
    df = df.copy()

    diff_cols = BASE_COLS.copy()
    if 'hpos_magnitude' in df.columns:
        diff_cols.append('hpos_magnitude')
    if 'hvel_magnitude' in df.columns:
        diff_cols.append('hvel_magnitude')

    if 'flight_id' in df.columns:
        for col in diff_cols:
            df[f'{col}_abs_diff'] = (
                df.groupby('flight_id')[col]
                  .transform(lambda x: x.diff().abs())
            )
    else:
        for col in diff_cols:
            df[f'{col}_abs_diff'] = df[col].diff().abs()

    return df


# ── Group 4: Cross-sensor consistency features ────────────────────────────────
# Compares signals from independent sensors to detect inconsistency.
# The key insight: a GPS attack cannot simultaneously fool the barometer.
# If GPS vertical innovation diverges while baro stays stable → attack signal.

def add_cross_sensor_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    baro_hpos_consistency:
        Correlation between baro_vpos rolling std and hpos_magnitude rolling std.
        During benign flight both are stable together.
        During spoofing: hpos_magnitude_roll_std rises while baro stays flat.
        During jamming: hpos_magnitude_roll_std collapses while baro continues.

        Implemented as the ratio: hpos_magnitude_roll_std / (baro_vpos_roll_std + eps)
        A ratio far from 1.0 in either direction signals cross-sensor inconsistency.

        eps prevents division by zero when baro_roll_std is very small.

    Note: only computed if both rolling std features exist (run after
    add_rolling_std_features).
    """
    df = df.copy()
    eps = 1e-6

    if 'hpos_magnitude_roll_std' in df.columns and 'baro_vpos_roll_std' in df.columns:
        df['baro_hpos_consistency'] = (
            df['hpos_magnitude_roll_std'] /
            (df['baro_vpos_roll_std'] + eps)
        )
    else:
        print('  [engineer] Warning: rolling std features not found — '
              'skipping baro_hpos_consistency. '
              'Run add_rolling_std_features before add_cross_sensor_features.')

    return df


# ── Master pipeline function ───────────────────────────────────────────────────

def engineer_features(
    df: pd.DataFrame,
    rolling_window: int = ROLLING_WINDOW,
    drop_nan_rows: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Master function — applies all feature engineering steps in the correct order.

    Parameters
    ----------
    df : pd.DataFrame
        Raw merged DataFrame from data_pipeline/merger.py.
        Must contain: timestamp, all raw active columns, label, flight_id.

    rolling_window : int
        Number of rows for rolling std computation.
        Default 20 rows = 4 seconds at 5 Hz.
        Increase to 50 (10s) if you want to capture the full jamming
        transition phase identified in EDA.

    drop_nan_rows : bool
        If True, drops rows where any feature is NaN after engineering.
        NaNs appear in the first (rolling_window - 1) rows of each flight
        because the rolling window has insufficient history.
        Set to False if you want to inspect the NaN pattern.

    verbose : bool
        Print progress messages.

    Returns
    -------
    pd.DataFrame
        Enriched DataFrame. Original raw columns are retained alongside
        derived features. Meta columns (timestamp, time_s, label, flight_id)
        are always preserved.

    Feature groups produced
    -----------------------
    Group 1 — Magnitude (2 features):
        hpos_magnitude, hvel_magnitude

    Group 2 — Rolling std (7 features, one per base + magnitude col):
        gps_hvel[0]_roll_std, gps_hvel[1]_roll_std,
        gps_hpos[0]_roll_std, gps_hpos[1]_roll_std,
        baro_vpos_roll_std,
        hpos_magnitude_roll_std, hvel_magnitude_roll_std

    Group 3 — Rate of change (7 features):
        gps_hvel[0]_abs_diff, gps_hvel[1]_abs_diff,
        gps_hpos[0]_abs_diff, gps_hpos[1]_abs_diff,
        baro_vpos_abs_diff,
        hpos_magnitude_abs_diff, hvel_magnitude_abs_diff

    Group 4 — Cross-sensor (1 feature):
        baro_hpos_consistency

    Total new features: 17
    Total input features to model: 5 (base) + 17 (derived) = 22
    """
    if verbose:
        print(f'\n[engineer] Starting feature engineering...')
        print(f'  Input shape: {df.shape}')

    # Step 1: Remove dead columns (all-zero / all-NaN)
    df = drop_dead_columns(df)

    # Step 2: Remove EDA-confirmed low-value columns
    df = drop_eda_excluded_columns(df)

    # Step 3: Magnitude features
    df = add_magnitude_features(df)
    if verbose:
        print(f'  [✓] Magnitude features added: hpos_magnitude, hvel_magnitude')

    # Step 4: Rolling std features
    # Must come AFTER magnitude so magnitude cols are included
    df = add_rolling_std_features(df, window=rolling_window)
    roll_std_cols = [c for c in df.columns if c.endswith('_roll_std')]
    if verbose:
        print(f'  [✓] Rolling std features added ({len(roll_std_cols)}): '
              f'{roll_std_cols}')

    # Step 5: Rate-of-change features
    # Must come AFTER magnitude so magnitude cols are included
    df = add_rate_of_change_features(df)
    diff_cols = [c for c in df.columns if c.endswith('_abs_diff')]
    if verbose:
        print(f'  [✓] Rate-of-change features added ({len(diff_cols)}): '
              f'{diff_cols}')

    # Step 6: Cross-sensor consistency
    # Must come AFTER rolling std (depends on _roll_std columns)
    df = add_cross_sensor_features(df)
    if verbose:
        print(f'  [✓] Cross-sensor feature added: baro_hpos_consistency')

    # Step 7: Drop NaN rows introduced by rolling window
    if drop_nan_rows:
        before = len(df)
        df = df.dropna().reset_index(drop=True)
        dropped = before - len(df)
        if verbose:
            print(f'  [✓] Dropped {dropped} NaN rows '
                  f'(first {rolling_window-1} rows per flight — expected)')

    if verbose:
        feature_cols = get_feature_columns(df)
        print(f'\n[engineer] Done.')
        print(f'  Output shape : {df.shape}')
        print(f'  Feature cols : {len(feature_cols)}')
        print(f'  Label balance:')
        if 'label' in df.columns:
            print(df['label'].value_counts().to_string())

    return df


# ── Helper: get the exact list of model input features ────────────────────────

def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Returns the ordered list of columns that should be fed to the model.
    Excludes all meta columns (timestamp, time_s, label, flight_id).

    This list is what gets saved to feature_columns.json in saved_models/
    and must be used identically at inference time.
    """
    exclude = set(META_COLS + ['timestamp', 'label_int', 'class_flight_id'])
    return [c for c in df.columns if c not in exclude]


# ── Standalone test (run this file directly to verify) ────────────────────────

if __name__ == '__main__':
    from pathlib import Path

    # Adjust path if running from a different working directory
    test_file = (Path(__file__).resolve().parent.parent.parent / 'data' / 'raw' / 'benign').glob('*estimator_innovations_0*.csv')

    test_file = next(test_file, None)

    if test_file is None:
        print('No test file found. Place a benign innovations CSV in data/raw/benign/')
    else:
        print(f'Testing with: {test_file.name}')
        df_raw = pd.read_csv(test_file)
        df_raw = df_raw.sort_values('timestamp').reset_index(drop=True)
        df_raw['time_s']    = (df_raw['timestamp'] - df_raw['timestamp'].iloc[0]) / 1e6
        df_raw['label']     = 'benign'
        df_raw['flight_id'] = 0

        df_engineered = engineer_features(df_raw, verbose=True)

        print('\n=== Feature columns that will be fed to the model ===')
        feature_cols = get_feature_columns(df_engineered)
        for i, col in enumerate(feature_cols, 1):
            print(f'  {i:02d}. {col}')

        print('\n=== Sample of engineered DataFrame (first 3 rows) ===')
        print(df_engineered[feature_cols].head(3).to_string())