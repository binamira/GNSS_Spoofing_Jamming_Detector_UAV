"""
src/data_pipeline/merger.py

Responsibility: combine per-class DataFrames from loader.py into one
master DataFrame ready for feature engineering.

For the current single-topic setup (estimator_innovations_0 only),
this module:
    1. Concatenates all three class DataFrames into one master DataFrame
    2. Assigns a globally unique flight_id across all classes
       (prevents spoofing flight_id=0 from clashing with benign flight_id=0)
    3. Adds an integer label column (0=benign, 1=spoofing, 2=jamming)
    4. Saves the master DataFrame to data/interim/ as a .parquet file

For future multi-topic use, this module also provides merge_two_topics()
which performs a merge_asof join between two topics on timestamp,
handling the frequency mismatch (e.g. 5 Hz innovations + 200 Hz sensor_combined).

Pipeline position
-----------------
loader → merger → engineer → scaler → windower → splitter

Output
------
data/interim/master_estimator_innovations_0.parquet
One row = one timestep from one flight.
Columns = all original raw columns + meta columns (label, label_int, flight_id, time_s).
No features engineered yet — that is engineer.py's job.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

# Replace line 36 in merger.py with this:
try:
    # When imported from notebook: src/ is in sys.path
    from data_pipeline.loader import load_all_classes, LABEL_MAP, VALID_CLASSES
except ModuleNotFoundError:
    # When running merger.py directly as a script
    from loader import load_all_classes, LABEL_MAP, VALID_CLASSES


# ── Constants ──────────────────────────────────────────────────────────────────

# Output directory for merged DataFrames
INTERIM_DIR = Path(__file__).resolve().parent.parent.parent / 'data' / 'interim'


# merge_asof tolerance in microseconds (PX4 timestamps are in µs)
# 200_000 µs = 200 ms — safe default for merging a 5 Hz topic with another 5 Hz topic
# Increase to 100_000 µs (100ms) if merging with a 10 Hz topic
DEFAULT_TOLERANCE_US = 200_000


# ── Single-topic master builder ────────────────────────────────────────────────

def build_master(
    dfs: dict[str, pd.DataFrame],
    save: bool = True,
    topic_name: str = 'estimator_innovations_0',
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Concatenate all three class DataFrames into one master DataFrame.
    Assigns globally unique flight_ids and integer labels.

    Parameters
    ----------
    dfs : dict
        Output of loader.load_all_classes().
        Keys: 'benign', 'spoofing', 'jamming'
        Values: DataFrames with label, flight_id, time_s columns

    save : bool
        If True, saves the master DataFrame to data/interim/ as .parquet.
        Parquet is used instead of CSV because:
          - 10–20× faster to read back on subsequent runs
          - Preserves column dtypes (no silent float→string conversions)
          - Smaller file size due to columnar compression

    topic_name : str
        Used as part of the output filename.

    verbose : bool
        Print progress and summary.

    Returns
    -------
    pd.DataFrame
        Master DataFrame with all flights from all classes.
        New columns added:
          label_int  : integer label (0=benign, 1=spoofing, 2=jamming)
          global_fid : globally unique flight ID across all classes
                       (replaces the per-class flight_id from loader)
    """
    if verbose:
        print(f'\n[merger] Building master DataFrame for topic: {topic_name}')

    frames   = []
    global_fid = 0  # counter that never resets across classes

    for class_name in VALID_CLASSES:
        if class_name not in dfs:
            raise KeyError(
                f"Class '{class_name}' not found in dfs dict. "
                f"Available: {list(dfs.keys())}"
            )

        df = dfs[class_name].copy()

        # Add integer label
        df['label_int'] = LABEL_MAP[class_name]

        # Re-assign flight_ids to be globally unique
        # e.g. benign has flight_ids [0,1,2], spoofing starts at 3, jamming at 6
        original_fids = sorted(df['flight_id'].unique())
        fid_remap     = {old: global_fid + i for i, old in enumerate(original_fids)}
        df['global_fid'] = df['flight_id'].map(fid_remap)

        if verbose:
            print(f'  {class_name}: {len(df):,} rows, '
                  f'{len(original_fids)} flight(s), '
                  f'global_fid range {global_fid}–{global_fid + len(original_fids) - 1}, '
                  f'label_int={LABEL_MAP[class_name]}')

        global_fid += len(original_fids)
        frames.append(df)

    # ── Concatenate ────────────────────────────────────────────────────────────
    master = pd.concat(frames, ignore_index=True)

    # Replace per-class flight_id with global_fid
    # Keep original flight_id as a reference column
    master = master.rename(columns={'flight_id': 'class_flight_id'})
    master = master.rename(columns={'global_fid': 'flight_id'})

    # ── Sort within each flight by timestamp ───────────────────────────────────
    master = master.sort_values(['flight_id', 'timestamp']).reset_index(drop=True)

    if verbose:
        print(f'\n[merger] Master DataFrame built.')
        print(f'  Total rows   : {len(master):,}')
        print(f'  Total flights: {master["flight_id"].nunique()}')
        print(f'  Columns      : {list(master.columns)}')
        print(f'\n  Class balance:')
        balance = master.groupby('label')['timestamp'].count()
        for lbl, count in balance.items():
            pct = count / len(master) * 100
            print(f'    {lbl:10s}: {count:,} rows ({pct:.1f}%)')

    # ── Save to interim ────────────────────────────────────────────────────────
    if save:
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        # Try parquet first (faster, smaller) — fall back to CSV if not installed
        # Install parquet support with: pip install pyarrow
        try:
            out_path = INTERIM_DIR / f'master_{topic_name}.parquet'
            master.to_parquet(out_path, index=False)
            size_mb = out_path.stat().st_size / 1e6
            if verbose:
                print(f'\n[merger] Saved → {out_path}  ({size_mb:.2f} MB)')
        except ImportError:
            out_path = INTERIM_DIR / f'master_{topic_name}.csv'
            master.to_csv(out_path, index=False)
            size_mb = out_path.stat().st_size / 1e6
            if verbose:
                print(f'\n[merger] pyarrow not installed — saved as CSV instead.')
                print(f'         Install with: pip install pyarrow')
                print(f'         Saved → {out_path}  ({size_mb:.2f} MB)')

    return master


# ── Multi-topic merge (for future use when adding a second topic) ──────────────

def merge_two_topics(
    df_base: pd.DataFrame,
    df_secondary: pd.DataFrame,
    tolerance_us: int = DEFAULT_TOLERANCE_US,
    direction: str = 'nearest',
    suffix_secondary: str = '_sec',
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Merge two topics on timestamp using pandas merge_asof.
    Handles frequency mismatch (e.g. 5 Hz base + 200 Hz secondary).

    Why merge_asof and not pd.merge?
    ---------------------------------
    pd.merge on timestamp requires exact equality — you would get almost
    no matching rows because two topics sampled at different rates will
    almost never have identical timestamps.

    merge_asof instead finds the nearest timestamp in df_secondary for
    each row in df_base, within a tolerance window. This correctly
    handles the case where innovations logs every 200ms and sensor_combined
    logs every 5ms — every innovations row gets the sensor_combined row
    whose timestamp is closest to it.

    Parameters
    ----------
    df_base : pd.DataFrame
        The anchor topic — all rows are kept.
        Typically estimator_innovations_0 (5 Hz).
        Must be sorted by timestamp before calling this function.

    df_secondary : pd.DataFrame
        The topic being joined onto df_base.
        Rows that don't match within tolerance become NaN.
        Must be sorted by timestamp before calling this function.

    tolerance_us : int
        Maximum timestamp difference (in microseconds) to consider a match.
        Default: 200_000 µs = 200 ms (safe for 5 Hz base topic).
        For a 10 Hz secondary topic: use 100_000 µs.
        For a 200 Hz secondary topic: use 5_000 µs (one sample period).

    direction : str
        'nearest' : match the closest timestamp in either direction
        'backward': match the most recent past timestamp (causal — no future leakage)
        'forward' : match the nearest future timestamp
        Use 'backward' for production/inference to avoid any future data leakage.
        'nearest' is fine for training EDA.

    suffix_secondary : str
        Column name suffix added to secondary topic columns to avoid
        name clashes with base topic columns.

    verbose : bool
        Print merge statistics.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame at the base topic's timestamps.
        Secondary topic columns are appended with suffix_secondary.
        Rows where no secondary match was found within tolerance have NaN
        in secondary columns.

    Example (for future use)
    -------------------------
    from src.data_pipeline.loader import load_topic
    from src.data_pipeline.merger import merge_two_topics

    df_innov  = load_topic(data_root, 'benign', 'estimator_innovations_0')
    df_sensor = load_topic(data_root, 'benign', 'sensor_combined_0')

    df_merged = merge_two_topics(
        df_base=df_innov,
        df_secondary=df_sensor,
        tolerance_us=200_000,   # 200ms — matches innovations 5Hz rate
        direction='nearest',
    )
    """
    if verbose:
        print(f'\n[merger] Merging two topics...')
        print(f'  Base      : {len(df_base):,} rows')
        print(f'  Secondary : {len(df_secondary):,} rows')
        print(f'  Tolerance : {tolerance_us/1000:.0f} ms')
        print(f'  Direction : {direction}')

    # Both must be sorted by timestamp for merge_asof to work
    df_base      = df_base.sort_values('timestamp').reset_index(drop=True)
    df_secondary = df_secondary.sort_values('timestamp').reset_index(drop=True)

    # Identify meta columns in secondary — these should NOT be duplicated
    meta_cols_secondary = ['timestamp', 'time_s', 'label', 'flight_id',
                           'class_flight_id', 'label_int']
    secondary_data_cols = [c for c in df_secondary.columns
                           if c not in meta_cols_secondary]

    # Rename secondary data columns to avoid clashes
    df_secondary_renamed = df_secondary[['timestamp'] + secondary_data_cols].copy()
    df_secondary_renamed = df_secondary_renamed.rename(
        columns={c: f'{c}{suffix_secondary}' for c in secondary_data_cols}
    )

    # Perform the merge
    merged = pd.merge_asof(
        df_base,
        df_secondary_renamed,
        on='timestamp',
        tolerance=tolerance_us,
        direction=direction,
    )

    # Report how many rows got a match vs NaN
    secondary_renamed_cols = [f'{c}{suffix_secondary}' for c in secondary_data_cols]
    if secondary_renamed_cols:
        check_col  = secondary_renamed_cols[0]
        n_matched  = merged[check_col].notna().sum()
        n_unmatched = merged[check_col].isna().sum()
        match_pct  = n_matched / len(merged) * 100

        if verbose:
            print(f'\n[merger] Merge complete.')
            print(f'  Output rows : {len(merged):,}')
            print(f'  Matched     : {n_matched:,} ({match_pct:.1f}%)')
            print(f'  Unmatched   : {n_unmatched:,} '
                  f'(NaN in secondary columns — within tolerance window)')

        if match_pct < 80:
            print(f'  [merger] WARNING: Only {match_pct:.1f}% of rows matched. '
                  f'Consider increasing tolerance_us or checking timestamp alignment.')

    return merged


# ── Load master from interim (skip re-building if already saved) ───────────────

def load_master(
    topic_name: str = 'estimator_innovations_0',
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load a previously saved master DataFrame from data/interim/.
    Use this instead of rebuild_master() on repeated runs to save time.

    Parameters
    ----------
    topic_name : str
        Must match the topic_name used when build_master() was called.

    Returns
    -------
    pd.DataFrame
        The master DataFrame as saved by build_master().
    """
    parquet_path = INTERIM_DIR / f'master_{topic_name}.parquet'
    csv_path     = INTERIM_DIR / f'master_{topic_name}.csv'

    if parquet_path.exists():
        path   = parquet_path
        master = pd.read_parquet(path)
    elif csv_path.exists():
        path   = csv_path
        master = pd.read_csv(path)
    else:
        raise FileNotFoundError(
            f'Master file not found in {INTERIM_DIR}.\n'
            f'Run build_master() first to create it.'
        )

    if verbose:
        print(f'[merger] Loaded master from {path}')
        print(f'  Rows   : {len(master):,}')
        print(f'  Flights: {master["flight_id"].nunique()}')
        print(f'  Classes: {master["label"].value_counts().to_dict()}')

    return master


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from pathlib import Path

    DATA_ROOT = Path(__file__).resolve().parent.parent.parent / 'data' / 'raw'
    TOPIC      = 'estimator_innovations_0'

    # Step 1: Load all classes
    dfs = load_all_classes(DATA_ROOT, TOPIC, verbose=True)

    # Step 2: Build master
    master = build_master(dfs, save=True, topic_name=TOPIC, verbose=True)

    # Step 3: Verify global flight_ids are unique across classes
    print('\n=== FLIGHT ID VERIFICATION ===')
    fid_check = master.groupby(['label', 'flight_id'])['timestamp'].count()
    print(fid_check.to_string())

    # Step 4: Verify no timestamp overlap between different flights
    print('\n=== TIMESTAMP RANGE PER FLIGHT ===')
    for fid in sorted(master['flight_id'].unique()):
        flight = master[master['flight_id'] == fid]
        label  = flight['label'].iloc[0]
        ts_min = flight['timestamp'].min()
        ts_max = flight['timestamp'].max()
        print(f'  flight_id={fid} ({label}): '
              f'{ts_min} → {ts_max}  ({len(flight)} rows)')