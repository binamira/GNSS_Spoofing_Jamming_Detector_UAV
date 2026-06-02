"""
src/simulation/realtime_detector.py

Real-time GNSS attack detector reading PX4 SITL ULog via pyulog.

HOW IT WORKS
------------
PX4 writes estimator_innovations to a .ulg binary log file continuously.
This script uses pyulog to read the log file, then tails it by periodically
re-reading the file and processing only new rows since the last read.

This approach reads the EXACT same fields as the training CSV:
    gps_hvel[0], gps_hvel[1], gps_vvel
    gps_hpos[0], gps_hpos[1]
    baro_vpos, heading

USAGE
-----
1. Find your current log file:
       pxh> logger status

2. Run detector:
       python src/simulation/realtime_detector.py \\
           --log /home/amira/PX4-Autopilot/build/px4_sitl_default/rootfs/log/2026-05-22/13_51_46.ulg

3. Arm and fly in QGroundControl — wait 30s for stable BENIGN output

4. Inject attacks in pxh>:
       param set SIM_GPS_BLOCK 1    (jamming)
       failure gps stuck            (spoofing)
       param set SIM_GPS_BLOCK 0    (restore)
       failure gps ok               (restore spoofing)

OUTPUT FILES (saved_models/artefacts/)
---------------------------------------
    simulation_log_YYYYMMDD_HHMMSS.csv    all classifications
    latency_log_YYYYMMDD_HHMMSS.csv       detection latency events
"""

import sys
import csv
import json
import time
import argparse
import numpy as np
from pathlib import Path
from collections import deque
from datetime import datetime

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

# ── Config ────────────────────────────────────────────────────────────────────
# Update LOG_PATH to match your current session.
# Run  pxh> logger status  to find the current log file path.

LOG_PATH = Path('/home/amira/PX4-Autopilot/build/px4_sitl_default'
                '/rootfs/log/2026-05-24/15_54_38.ulg')

CONFIG = {
    'log_path'          : LOG_PATH,
    'poll_interval_s'   : 0.5,    # re-read log file every 500ms
    'window_size'       : 50,     # rows = 10 seconds at 5 Hz
    'step_size'         : 10,     # rows = 2  seconds at 5 Hz
    'feature_cols_path' : PROJECT_ROOT / 'data' / 'processed' / 'feature_columns.json',
    'scaler_path'       : PROJECT_ROOT / 'saved_models' / 'registry' / 'scaler.joblib',
    'model_path'        : PROJECT_ROOT / 'saved_models' / 'runs' / 'xgboost' / 'xgboost_model.joblib',
    'agg_cols_path'     : PROJECT_ROOT / 'saved_models' / 'runs' / 'xgboost' / 'agg_feature_cols.json',
    'output_dir'        : PROJECT_ROOT / 'saved_models' / 'artefacts',
    'topic_name'        : 'estimator_innovations',
}

LABEL_MAP  = {0: 'BENIGN',    1: 'SPOOFING',              2: 'JAMMING'}
LABEL_ICON = {0: '✓  BENIGN', 1: '⚠  SPOOFING DETECTED',  2: '✗  JAMMING DETECTED'}


# ── Pipeline loader ────────────────────────────────────────────────────────────

def load_pipeline(config: dict) -> tuple:
    from joblib import load as joblib_load
    print('[detector] Loading pipeline...')
    with open(config['feature_cols_path']) as f:
        feature_cols = json.load(f)
    scaler = joblib_load(config['scaler_path'])
    model  = joblib_load(config['model_path'])
    with open(config['agg_cols_path']) as f:
        agg_cols = json.load(f)
    print(f'  Scaler  : {scaler.n_features_in_} features')
    print(f'  Model   : XGBoost')
    print(f'  Cols    : {len(feature_cols)} base | {len(agg_cols)} aggregated')
    return scaler, model, feature_cols, agg_cols


# ── Log file setup ─────────────────────────────────────────────────────────────

def setup_logs(config: dict) -> tuple:
    out_dir = Path(config['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    clf_path   = out_dir / f'simulation_log_{ts}.csv'
    clf_file   = open(clf_path, 'w', newline='', encoding='utf-8')
    clf_writer = csv.writer(clf_file)
    clf_writer.writerow([
        'elapsed_s', 'rows_received', 'window_index',
        'prediction_int', 'prediction_label',
        'prob_benign', 'prob_spoofing', 'prob_jamming', 'confidence',
        'gps_hpos0_mean', 'gps_hpos1_mean', 'hpos_mag_mean',
        'gps_hvel0_mean', 'baro_vpos_mean',
    ])

    lat_path   = out_dir / f'latency_log_{ts}.csv'
    lat_file   = open(lat_path, 'w', newline='', encoding='utf-8')
    lat_writer = csv.writer(lat_file)
    lat_writer.writerow([
        'event_type', 'attack_type', 'event_elapsed_s',
        'rows_at_event', 'window_index',
        'latency_s', 'latency_windows', 'latency_rows',
        'detected_as', 'notes',
    ])

    print(f'\n[detector] Logs:')
    print(f'  Classification : {clf_path}')
    print(f'  Latency        : {lat_path}')
    return clf_writer, lat_writer, clf_file, lat_file


# ── ULog tail reader ───────────────────────────────────────────────────────────

class ULogTailReader:
    """
    Reads estimator_innovations from a live PX4 ULog file using pyulog.

    On each poll() call, re-reads the entire file and returns only
    rows that are new since the last poll. This approach is reliable
    because pyulog handles all ULog binary parsing internally.

    The trade-off is that re-reading a large file takes slightly longer
    than binary tailing, but at 5 Hz and 500ms poll interval this is
    negligible for typical SITL log sizes.
    """

    def __init__(self, log_path: str, topic_name: str):
        self.log_path   = str(log_path)
        self.topic_name = topic_name
        self.last_row   = 0    # index of last row already processed
        self.fields     = None # confirmed field list

    def open(self) -> bool:
        """
        Initial read to confirm topic exists and get field list.
        Returns True if topic found, False otherwise.
        """
        try:
            from pyulog import ULog
            u = ULog(self.log_path, message_name_filter_list=[self.topic_name])
            datasets = [d for d in u.data_list if d.name == self.topic_name]
            if not datasets:
                print(f'[reader] Topic "{self.topic_name}" not found in log.')
                print(f'[reader] Available: {[d.name for d in u.data_list]}')
                return False

            d = datasets[0]
            self.fields = list(d.data.keys())
            n_existing  = len(d.data['timestamp'])

            print(f'[reader] Topic "{self.topic_name}" found')
            print(f'[reader] Fields : {[f for f in self.fields if f not in ("timestamp","timestamp_sample")]}')
            print(f'[reader] Existing rows in log: {n_existing}')
            print(f'[reader] Starting from row {n_existing} (skipping historical data)')

            # Skip all existing rows — only process new ones from now on
            self.last_row = n_existing
            return True

        except Exception as e:
            print(f'[reader] Failed to open log: {e}')
            return False

    def poll(self) -> list:
        """
        Re-read the log file and return any new rows since last poll.

        Returns list of dicts — one per new estimator_innovations row.
        Each dict maps field name → value, identical to training CSV columns.
        """
        try:
            from pyulog import ULog
            u = ULog(self.log_path, message_name_filter_list=[self.topic_name])
            datasets = [d for d in u.data_list if d.name == self.topic_name]

            if not datasets:
                return []

            d        = datasets[0]
            n_total  = len(d.data['timestamp'])

            if n_total <= self.last_row:
                return []   # no new rows

            # Extract only new rows
            new_rows = []
            for i in range(self.last_row, n_total):
                row_dict = {field: d.data[field][i] for field in self.fields}
                new_rows.append(row_dict)

            self.last_row = n_total
            return new_rows

        except Exception:
            return []   # file may be mid-write — retry on next poll


# ── Row extraction ─────────────────────────────────────────────────────────────

def extract_row(row_dict: dict) -> list:
    """
    Extract 7 raw innovation values from a uORB row dict.

    Column order matches training CSV estimator_innovations_0.csv:
        0  gps_hvel[0]
        1  gps_hvel[1]
        2  gps_vvel      (present but dropped in feature engineering)
        3  gps_hpos[0]
        4  gps_hpos[1]
        5  baro_vpos
        6  heading       (present but dropped in feature engineering)
    """
    try:
        return [
            float(row_dict.get('gps_hvel[0]', 0.0)),
            float(row_dict.get('gps_hvel[1]', 0.0)),
            float(row_dict.get('gps_vvel',    0.0)),
            float(row_dict.get('gps_hpos[0]', 0.0)),
            float(row_dict.get('gps_hpos[1]', 0.0)),
            float(row_dict.get('baro_vpos',   0.0)),
            float(row_dict.get('heading',     0.0)),
        ]
    except (TypeError, ValueError):
        return None


# ── Feature engineering ────────────────────────────────────────────────────────

def engineer_window(W: np.ndarray) -> np.ndarray:
    """
    Apply the same 22-feature engineering as src/features/engineer.py.

    W : (50, 7) raw innovation rows — column order as returned by extract_row()

    Returns (50, 22) float32 matching training feature order:
        [0:5]   base: hvel0, hvel1, hpos0, hpos1, baro_vpos
        [5]     hpos_magnitude
        [6]     hvel_magnitude
        [7:14]  rolling std (window=20) of base + magnitude cols
        [14:21] abs diff of base + magnitude cols
        [21]    baro_hpos_consistency ratio
    """
    ROLL = 20

    # Base — drop gps_vvel (col 2) and heading (col 6)
    base = np.column_stack([W[:,0], W[:,1], W[:,3], W[:,4], W[:,5]])

    # Magnitudes
    hpos_mag = np.sqrt(W[:,3]**2 + W[:,4]**2)
    hvel_mag = np.sqrt(W[:,0]**2 + W[:,1]**2)

    # Rolling std
    def roll_std(col):
        out = np.zeros(len(col), dtype=np.float32)
        for i in range(ROLL - 1, len(col)):
            out[i] = float(col[i - ROLL + 1:i + 1].std())
        return out

    # Abs diff
    def abs_diff(col):
        out    = np.zeros(len(col), dtype=np.float32)
        out[1:] = np.abs(np.diff(col)).astype(np.float32)
        return out

    src = [W[:,0], W[:,1], W[:,3], W[:,4], W[:,5], hpos_mag, hvel_mag]
    roll_arr = np.column_stack([roll_std(c) for c in src])
    diff_arr = np.column_stack([abs_diff(c) for c in src])

    # Cross-sensor consistency
    eps         = 1e-6
    consistency = roll_arr[:, 5] / (roll_arr[:, 4] + eps)

    return np.nan_to_num(np.column_stack([
        base,
        hpos_mag[:, None],
        hvel_mag[:, None],
        roll_arr,
        diff_arr,
        consistency[:, None],
    ]), nan=0.0).astype(np.float32)


def scale_and_aggregate(window_eng: np.ndarray, scaler) -> np.ndarray:
    """Scale (50,22) → mean+std+max → (1,66) for XGBoost."""
    s = scaler.transform(window_eng)
    return np.hstack([s.mean(0), s.std(0), s.max(0)]).reshape(1,-1).astype(np.float32)


# ── Latency tracker ────────────────────────────────────────────────────────────

class LatencyTracker:
    """
    Records attack injection and detection events with latency measurement.

    Events:
        ATTACK_START     — operator marks attack injection time
        FIRST_DETECTION  — first window classified as the attack type
        RECOVERY         — first BENIGN window after attack
    """

    def __init__(self, lat_writer):
        self.lat_writer        = lat_writer
        self.attack_start_s    = None
        self.attack_start_rows = None
        self.attack_start_win  = None
        self.attack_type       = None
        self.detected          = False
        self.prev_label        = 0

    def mark_attack_start(self, elapsed_s, n_rows, win_idx,
                          attack_type, lat_file):
        self.attack_start_s    = elapsed_s
        self.attack_start_rows = n_rows
        self.attack_start_win  = win_idx
        self.attack_type       = attack_type
        self.detected          = False

        self.lat_writer.writerow([
            'ATTACK_START', attack_type,
            round(elapsed_s, 3), n_rows, win_idx,
            '', '', '', '',
            f'{attack_type} injection marked by operator',
        ])
        lat_file.flush()
        print(f'\n[latency] ▶ Attack start: {attack_type} at {elapsed_s:.2f}s\n')

    def update(self, pred, elapsed_s, n_rows, win_idx, lat_file):
        label = LABEL_MAP[pred]

        # First detection after attack start
        if (self.attack_start_s is not None and
                not self.detected and pred != 0):

            lat_s    = round(elapsed_s - self.attack_start_s, 3)
            lat_wins = win_idx - self.attack_start_win
            lat_rows = n_rows  - self.attack_start_rows
            self.detected = True

            self.lat_writer.writerow([
                'FIRST_DETECTION', self.attack_type,
                round(elapsed_s, 3), n_rows, win_idx,
                lat_s, lat_wins, lat_rows, label,
                f'Detected as {label} after {lat_s}s',
            ])
            lat_file.flush()

            print(f'\n[latency] ★ FIRST DETECTION')
            print(f'  Type        : {self.attack_type}')
            print(f'  Detected as : {label}')
            print(f'  Latency     : {lat_s:.2f}s | '
                  f'{lat_wins} windows | {lat_rows} rows\n')

        # Recovery to benign
        if self.prev_label != 0 and pred == 0:
            self.lat_writer.writerow([
                'RECOVERY', self.attack_type or 'UNKNOWN',
                round(elapsed_s, 3), n_rows, win_idx,
                '', '', '', 'BENIGN',
                'Returned to BENIGN',
            ])
            lat_file.flush()
            print(f'\n[latency] ↩ Recovery to BENIGN at {elapsed_s:.2f}s\n')
            self.attack_start_s    = None
            self.attack_start_rows = None
            self.attack_start_win  = None
            self.attack_type       = None
            self.detected          = False

        self.prev_label = pred


# ── Main detection loop ────────────────────────────────────────────────────────

def run_detector(config: dict = CONFIG) -> None:
    log_path = Path(config['log_path'])
    print(f'[detector] Log file : {log_path}')

    if not log_path.exists():
        print(f'[detector] ERROR: Log file not found.')
        print(f'[detector] Run  pxh> logger status  and use --log argument.')
        sys.exit(1)

    # Load pipeline
    scaler, model, feature_cols, agg_cols = load_pipeline(config)

    # Setup output logs
    clf_writer, lat_writer, clf_file, lat_file = setup_logs(config)

    # Open ULog reader — skip existing rows, only process new ones
    reader = ULogTailReader(log_path, config['topic_name'])
    if not reader.open():
        sys.exit(1)

    # Detection state
    buffer           = deque(maxlen=config['window_size'])
    latency          = LatencyTracker(lat_writer)
    n_rows           = 0
    n_since_classify = 0
    win_idx          = 0
    t0               = time.time()
    last_pred        = 0
    no_data_count    = 0

    print(f'\n[detector] Polling for new rows every {config["poll_interval_s"]}s...')
    print(f'[detector] Arm and fly in QGroundControl, then inject attacks\n')
    print(f'  {"Elapsed":>8}  {"Rows":>5}  {"Win":>4}  '
          f'{"Classification":<30}  Probs (B / S / J)')
    print(f'  {"-"*85}')

    while True:
        new_rows = reader.poll()

        if not new_rows:
            no_data_count += 1
            if no_data_count % 10 == 0:
                elapsed = time.time() - t0
                print(f'  {elapsed:>7.1f}s  '
                      f'Waiting for new data... '
                      f'(buffer={len(buffer)}/{config["window_size"]} rows)')
            time.sleep(config['poll_interval_s'])
            continue

        no_data_count = 0

        for row_dict in new_rows:
            row = extract_row(row_dict)
            if row is None:
                continue

            buffer.append(row)
            n_rows           += 1
            n_since_classify += 1
            elapsed           = time.time() - t0

            # Check for attack injection signal from attack_injector.py
            import json
            signal_path = Path('/tmp/px4_attack_signal.json')
            if signal_path.exists():
                try:
                    sig = json.loads(signal_path.read_text())
                    if sig['event'] == 'ATTACK_START' and not latency.attack_start_s:
                        latency.mark_attack_start(
                            elapsed_s=elapsed,
                            n_rows=n_rows,
                            win_idx=win_idx,
                            attack_type=sig['attack_type'],
                            lat_file=lat_file,
                        )
                        signal_path.unlink()  # delete after reading
                    elif sig['event'] == 'RESTORE':
                        signal_path.unlink()
                except Exception:
                    pass

            # Classify every step_size rows once buffer is full
            if (len(buffer) >= config['window_size'] and
                    n_since_classify >= config['step_size']):

                n_since_classify = 0
                win_idx         += 1

                W_raw = np.array(buffer, dtype=np.float32)

                # Diagnostic values
                gps_hpos0_mean = float(W_raw[:, 3].mean())
                gps_hpos1_mean = float(W_raw[:, 4].mean())
                hpos_mag_mean  = float(np.sqrt(W_raw[:,3]**2 + W_raw[:,4]**2).mean())
                gps_hvel0_mean = float(W_raw[:, 0].mean())
                baro_vpos_mean = float(W_raw[:, 5].mean())

                # Engineer → scale → aggregate → classify
                W_eng = engineer_window(W_raw)
                X_agg = scale_and_aggregate(W_eng, scaler)
                pred  = int(model.predict(X_agg)[0])
                probs = model.predict_proba(X_agg)[0]
                conf  = float(probs[pred])
                icon  = LABEL_ICON[pred]

                print(f'  {elapsed:>7.2f}s  '
                      f'{n_rows:>5}  '
                      f'{win_idx:>4}  '
                      f'{icon:<30}  '
                      f'B={probs[0]:.3f} '
                      f'S={probs[1]:.3f} '
                      f'J={probs[2]:.3f}  '
                      f'conf={conf:.3f}')

                clf_writer.writerow([
                    round(elapsed, 3), n_rows, win_idx, pred,
                    LABEL_MAP[pred],
                    round(float(probs[0]), 4),
                    round(float(probs[1]), 4),
                    round(float(probs[2]), 4),
                    round(conf, 4),
                    round(gps_hpos0_mean, 4),
                    round(gps_hpos1_mean, 4),
                    round(hpos_mag_mean,  4),
                    round(gps_hvel0_mean, 4),
                    round(baro_vpos_mean, 4),
                ])
                clf_file.flush()

                latency.update(pred, elapsed, n_rows, win_idx, lat_file)
                last_pred = pred

            elif n_rows % 5 == 0 and len(buffer) < config['window_size']:
                elapsed = time.time() - t0
                print(f'  {elapsed:>7.2f}s  '
                      f'{n_rows:>5}     -  '
                      f'Buffering '
                      f'{len(buffer):>2}/{config["window_size"]} rows...')

        time.sleep(config['poll_interval_s'])


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='PX4 SITL GNSS attack detector — reads live ULog via pyulog'
    )
    parser.add_argument(
        '--log', type=str, default=None,
        help='Full path to live PX4 ULog file. '
             'Run  pxh> logger status  to find it.'
    )
    args = parser.parse_args()

    if args.log:
        CONFIG['log_path'] = Path(args.log)

    print('=' * 70)
    print('  PX4 SITL Real-Time GNSS Attack Detector')
    print('  Source : estimator_innovations via pyulog (direct ULog read)')
    print('  Model  : XGBoost')
    print('=' * 70)
    print()
    print(f'  Log file : {CONFIG["log_path"]}')
    print()
    print('  BEFORE RUNNING — make sure PX4 SITL is running and logging')
    print()
    print('  FLIGHT SEQUENCE:')
    print('    1. Arm and takeoff in QGroundControl')
    print('    2. Wait 30s for stable BENIGN output')
    print('    3. Inject attack in pxh>:')
    print('         param set SIM_GPS_BLOCK 1   → jamming')
    print('         failure gps stuck           → spoofing')
    print('    4. Restore in pxh>:')
    print('         param set SIM_GPS_BLOCK 0   → restore jamming')
    print('         failure gps ok              → restore spoofing')
    print()
    print('  OUTPUT → saved_models/artefacts/')
    print('    simulation_log_*.csv   all classifications')
    print('    latency_log_*.csv      detection latency events')
    print()
    print('  Press Ctrl+C to stop.')
    print('=' * 70)
    print()

    try:
        run_detector(CONFIG)
    except KeyboardInterrupt:
        print('\n[detector] Stopped by user.')
        print(f'[detector] Logs saved to: {CONFIG["output_dir"]}')
    except Exception as e:
        print(f'\n[detector] Fatal error: {e}')
        import traceback
        traceback.print_exc()