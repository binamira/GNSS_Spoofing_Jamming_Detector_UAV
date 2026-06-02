"""
src/data_pipeline/loader.py

Responsibility: find and load raw CSV files from data/raw/.
Produces one DataFrame per class with meta columns attached.
Does NOT merge, engineer, or scale — those are separate steps.

Expected folder layout
----------------------
data/raw/
├── benign/
│   └── ace-benign-log_0_2033-8-19-16-27-30_estimator_innovations_0.csv
├── spoofing/
│   └── ace-spoofing-hackrf-log_5_2033-8-19-17-14-18_estimator_innovations_0.csv
└── jamming/
    └── ace-jamming-log_1_2033-8-19-16-46-46_estimator_innovations_0.csv

Each folder may contain multiple flight files for the same topic.
All files for a class+topic are concatenated into one DataFrame.

Meta columns added by this module
----------------------------------
label       : string class name  ('benign', 'spoofing', 'jamming')
flight_id   : integer, unique per flight within a class
              (used by merger and windower to prevent cross-flight bleed)
time_s      : float, seconds elapsed from the start of that individual flight
              (resets to 0.0 at the start of every flight)
"""

import pandas as pd
from pathlib import Path
from typing import Optional

# ── Constants ──────────────────────────────────────────────────────────────────

# Valid class names — must match the subfolder names in data/raw/
VALID_CLASSES = ('benign', 'spoofing', 'jamming')

# Label map used downstream by the model
# Stored here so loader, engineer, and model all reference the same mapping
LABEL_MAP = {
    'benign':   0,
    'spoofing': 1,
    'jamming':  2,
}


# ── Core loading function ──────────────────────────────────────────────────────

def load_topic(
    data_root: str | Path,
    class_name: str,
    topic: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load all CSV files for a given class and topic from data/raw/.

    Parameters
    ----------
    data_root : str or Path
        Path to the data/raw/ directory.
        Example: Path('../data/raw')

    class_name : str
        One of 'benign', 'spoofing', 'jamming'.
        Must match the subfolder name exactly.

    topic : str
        The PX4 ULog topic name to load.
        Example: 'estimator_innovations_0'
        The function looks for CSV files whose name contains this string.

    verbose : bool
        Print a summary line for each file loaded.

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame of all flights for this class+topic.
        Sorted by timestamp within each flight.
        Contains all original columns plus: label, flight_id, time_s.

    Raises
    ------
    ValueError
        If class_name is not one of the valid class names.
    FileNotFoundError
        If the class folder does not exist, or no matching CSV files found.
    """
    # ── Validate inputs ────────────────────────────────────────────────────────
    if class_name not in VALID_CLASSES:
        raise ValueError(
            f"class_name must be one of {VALID_CLASSES}, got '{class_name}'"
        )

    data_root  = Path(data_root)
    class_dir  = data_root / class_name

    if not class_dir.exists():
        raise FileNotFoundError(
            f"Class folder not found: {class_dir}\n"
            f"Expected structure: data/raw/{class_name}/"
        )

    # ── Find matching CSV files ────────────────────────────────────────────────
    # Glob for any CSV whose filename contains the topic string
    files = sorted(class_dir.glob(f'*{topic}*.csv'))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in '{class_dir}' matching topic '{topic}'.\n"
            f"Files present: {[f.name for f in class_dir.glob('*.csv')]}"
        )

    # ── Load and annotate each flight ─────────────────────────────────────────
    frames = []
    for flight_id, filepath in enumerate(files):
        df = pd.read_csv(filepath)

        # Sort by timestamp — never assume files are pre-sorted
        df = df.sort_values('timestamp').reset_index(drop=True)

        # Check for duplicate timestamps within a flight (data quality issue)
        n_dupes = df['timestamp'].duplicated().sum()
        if n_dupes > 0:
            if verbose:
                print(f'  [loader] Warning: {n_dupes} duplicate timestamps '
                      f'in {filepath.name} — keeping first occurrence')
            df = df.drop_duplicates(subset='timestamp', keep='first')

        # Add time_s: seconds from the start of this specific flight
        # Resets to 0 for every flight — important for windower alignment
        df['time_s'] = (df['timestamp'] - df['timestamp'].iloc[0]) / 1e6

        # Add meta columns
        df['label']     = class_name
        df['flight_id'] = flight_id  # unique within this class only
        # Note: merger.py will create a globally unique flight_id
        #       by combining class + flight_id if needed

        # Log duration and row count
        duration = df['time_s'].max()
        hz        = round(len(df) / duration, 1) if duration > 0 else 0

        if verbose:
            print(f'  [loader] Loaded: {filepath.name}')
            print(f'           rows={len(df):,}  '
                  f'duration={duration:.1f}s  '
                  f'hz=~{hz}  '
                  f'flight_id={flight_id}')

        frames.append(df)

    # ── Concatenate all flights for this class ─────────────────────────────────
    combined = pd.concat(frames, ignore_index=True)

    if verbose:
        print(f'\n  [loader] {class_name.upper()} — {topic}')
        print(f'           total rows : {len(combined):,}')
        print(f'           flights    : {len(files)}')

    return combined


# ── Convenience: load all three classes at once ────────────────────────────────

def load_all_classes(
    data_root: str | Path,
    topic: str,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Load all three classes for a given topic in one call.

    Returns
    -------
    dict with keys 'benign', 'spoofing', 'jamming'
    Each value is the DataFrame returned by load_topic().

    Example
    -------
    from src.data_pipeline.loader import load_all_classes

    dfs = load_all_classes(
        data_root='../data/raw',
        topic='estimator_innovations_0'
    )
    df_benign  = dfs['benign']
    df_spoofed = dfs['spoofing']
    df_jammed  = dfs['jamming']
    """
    if verbose:
        print(f'\n[loader] Loading topic: {topic}')
        print(f'         data_root   : {Path(data_root).resolve()}')

    result = {}
    for class_name in VALID_CLASSES:
        if verbose:
            print(f'\n  Loading {class_name}...')
        result[class_name] = load_topic(
            data_root=data_root,
            class_name=class_name,
            topic=topic,
            verbose=verbose,
        )

    if verbose:
        total = sum(len(v) for v in result.values())
        print(f'\n[loader] All classes loaded. Total rows: {total:,}')

    return result


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from pathlib import Path

    DATA_ROOT = Path(__file__).resolve().parent.parent.parent / 'data' / 'raw'
    TOPIC     = 'estimator_innovations_0'

    dfs = load_all_classes(DATA_ROOT, TOPIC, verbose=True)

    print('\n=== LABEL MAP (class → integer) ===')
    for k, v in LABEL_MAP.items():
        print(f'  {k} → {v}')

    print('\n=== META COLUMNS CHECK ===')
    for class_name, df in dfs.items():
        print(f'  {class_name}: label={df["label"].unique()}, '
              f'flight_ids={sorted(df["flight_id"].unique())}, '
              f'time_s range={df["time_s"].min():.1f}–{df["time_s"].max():.1f}s')