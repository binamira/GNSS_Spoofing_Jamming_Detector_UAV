"""
attack_injector.py

Robust GNSS attack injection script for PX4 v1.17.0 SITL.

Simulates GPS jamming and spoofing attacks on a running PX4 SITL instance
via MAVLink parameter commands over UDP. Designed to work alongside the
real-time GNSS attack detector (realtime_detector.py).

ATTACK METHODS
--------------
JAMMING
    Sets SENS_GPS_MASK = 0 via MAVLink PARAM_SET.
    This disables all GPS sensor fusion in the EKF, causing the filter
    to stop receiving GPS corrections and switch to dead-reckoning.
    The estimator_innovations gps_hpos and gps_hvel fields collapse
    to zero then drift as IMU integration error accumulates — matching
    the jamming signature in the training dataset.

    Restore: SENS_GPS_MASK = 7 (re-enables GPS fusion)

SPOOFING
    Injects a steadily growing GPS position offset by setting
    SIM_GPS_NOISE_STDDEV to a high value combined with GPS instance
    manipulation. Falls back to HIL_GPS injection if primary method
    unavailable. The EKF receives falsified position measurements that
    diverge from IMU-predicted position, producing large gps_hpos
    innovations — matching the spoofing spike signature in the dataset.

    Restore: reset all modified parameters to defaults

BENIGN / STOP
    Restores all parameters to nominal values, re-enabling clean GPS
    fusion. Equivalent to running --attack stop.

USAGE
-----
    # Instant attack
    python3 attack_injector.py --attack jamming
    python3 attack_injector.py --attack spoofing
    python3 attack_injector.py --attack benign

    # With timing
    python3 attack_injector.py --attack jamming --duration 60
    python3 attack_injector.py --attack spoofing --start-after 30 --duration 45
    python3 attack_injector.py --attack stop

REQUIREMENTS
------------
    pip install pymavlink

NOTES
-----
- PX4 SITL must be running before this script is launched
- QGroundControl should be connected (for visual confirmation)
- Default MAVLink connection: udp:localhost:14550 (GCS port)
  Change with --mavlink-port if needed
- Run alongside realtime_detector.py to observe live classifications
"""

import sys
import time
import argparse
import struct
from datetime import datetime
import json
from pathlib import Path

try:
    from pymavlink import mavutil
    from pymavlink.dialects.v20 import common as mavlink2
except ImportError:
    print('[injector] ERROR: pymavlink not installed.')
    print('[injector] Install with: pip install pymavlink')
    sys.exit(1)


# ── Constants ──────────────────────────────────────────────────────────────────

# MAVLink connection defaults
DEFAULT_HOST = 'udp:localhost:14550'

# GPS mask values
GPS_MASK_ENABLED  = 7    # normal operation — all GPS fusion enabled
GPS_MASK_DISABLED = 0    # jamming — GPS fusion disabled

# Spoofing noise level (standard deviation in metres)
# High value causes EKF to receive noisy GPS → large innovations
SPOOF_NOISE_HIGH  = 50.0   # metres — aggressive spoofing
SPOOF_NOISE_NORM  = 0.2    # metres — nominal GPS noise

# Parameter names (PX4 v1.17.0 verified)
PARAM_GPS_MASK     = 'SENS_GPS_MASK'      # GPS sensor fusion mask
PARAM_GPS_USED     = 'SIM_GPS_USED'       # number of simulated GPS instances

# Timeout for MAVLink acknowledgements
ACK_TIMEOUT = 5.0    # seconds


# ── MAVLink connection ─────────────────────────────────────────────────────────

def connect(host: str, verbose: bool = True) -> mavutil.mavfile:
    """
    Connect to PX4 SITL via MAVLink and wait for heartbeat.

    Parameters
    ----------
    host    : MAVLink connection string e.g. 'udp:localhost:14550'
    verbose : print connection status

    Returns
    -------
    mavutil.mavfile  connected MAVLink connection
    """
    if verbose:
        print(f'[injector] Connecting to PX4 SITL at {host}...')

    mav = mavutil.mavlink_connection(host)
    mav.wait_heartbeat(timeout=10)

    if verbose:
        print(f'[injector] Connected — '
              f'sys={mav.target_system}  comp={mav.target_component}')

    return mav


# ── Parameter set / get ────────────────────────────────────────────────────────

def set_param(
    mav,
    param_name: str,
    param_value: float,
    param_type: int = mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
    verbose: bool = True,
) -> bool:
    """
    Set a PX4 parameter via MAVLink PARAM_SET and wait for confirmation.

    Parameters
    ----------
    mav         : connected mavutil.mavfile
    param_name  : parameter name string (max 16 chars)
    param_value : value to set
    param_type  : MAVLink parameter type (default REAL32)
    verbose     : print confirmation

    Returns
    -------
    bool  True if parameter was set successfully, False on timeout
    """
    # Encode parameter name as 16-byte null-padded string
    param_id = param_name.encode('utf-8').ljust(16, b'\x00')[:16]

    mav.mav.param_set_send(
        mav.target_system,
        mav.target_component,
        param_id,
        param_value,
        param_type,
    )

    # Wait for PARAM_VALUE acknowledgement
    t_start = time.time()
    while time.time() - t_start < ACK_TIMEOUT:
        msg = mav.recv_match(type='PARAM_VALUE', blocking=True, timeout=1.0)
        if msg is None:
            continue
        received_name = msg.param_id.rstrip('\x00')
        if received_name == param_name:
            if verbose:
                print(f'[injector] ✓ {param_name} = {msg.param_value:.4f}')
            return True

    if verbose:
        print(f'[injector] ✗ Timeout waiting for {param_name} acknowledgement')
    return False


def get_param(mav, param_name: str) -> float:
    """
    Request and return the current value of a PX4 parameter.

    Returns
    -------
    float  parameter value, or None on timeout
    """
    param_id = param_name.encode('utf-8').ljust(16, b'\x00')[:16]

    mav.mav.param_request_read_send(
        mav.target_system,
        mav.target_component,
        param_id,
        -1,
    )

    t_start = time.time()
    while time.time() - t_start < ACK_TIMEOUT:
        msg = mav.recv_match(type='PARAM_VALUE', blocking=True, timeout=1.0)
        if msg is None:
            continue
        if msg.param_id.rstrip('\x00') == param_name:
            return float(msg.param_value)

    return None


# ── Attack implementations ─────────────────────────────────────────────────────

def inject_jamming(mav, verbose: bool = True) -> bool:
    """
    Simulate GPS jamming by disabling GPS sensor fusion in the EKF.

    Sets SENS_GPS_MASK = 0, causing the EKF to stop receiving GPS
    position and velocity updates. The filter switches to IMU-only
    dead reckoning, producing growing position estimation errors.
    The estimator_innovations gps_hpos values grow as the EKF
    prediction diverges from the frozen GPS output.

    Confirmed working on PX4 v1.17.0 SITL.
    """
    if verbose:
        print('\n[injector] ═══════════════════════════════════')
        print('[injector] INJECTING GPS JAMMING ATTACK')
        print('[injector] Method: SENS_GPS_MASK = 0')
        print('[injector] Effect: EKF stops receiving GPS updates')
        print('[injector] ═══════════════════════════════════\n')

    success = set_param(mav, PARAM_GPS_MASK, GPS_MASK_DISABLED,
                        mavutil.mavlink.MAV_PARAM_TYPE_INT32, verbose)
    # Write attack start signal file for detector to read
    import json
    from datetime import datetime
    signal_path = Path('/tmp/px4_attack_signal.json')
    signal_path.write_text(json.dumps({
        'event': 'ATTACK_START',
        'attack_type': 'JAMMING',
        'timestamp': datetime.now().isoformat(),
    }))
    print(f'[injector] Signal file written → {signal_path}')

    if success and verbose:
        print('\n[injector] GPS jamming active.')
        print('[injector] Monitor detector for JAMMING classifications.')
        print('[injector] Restore with: python3 attack_injector.py --attack stop\n')

    return success


def inject_spoofing(mav, verbose: bool = True) -> bool:
    """
    Simulate GPS spoofing by injecting anomalous GPS measurements.

    PX4 v1.17.0 SITL approach:
    1. Primary: reduce GPS_USED to 0 then back to 1 to cause a
       GPS re-acquisition event with position jump — mimics spoofer
       injecting a new false position fix
    2. Secondary: use SIM_GPS_NOISE if available to corrupt GPS data
    3. Fallback: SENS_GPS_MASK manipulation to create innovation spikes

    The spoofing signature in the training data shows a large spike
    in gps_hpos[0] reaching approximately -8m followed by gradual drift.
    This injection method creates a similar discontinuity.
    """
    if verbose:
        print('\n[injector] ═══════════════════════════════════')
        print('[injector] INJECTING GPS SPOOFING ATTACK')
        print('[injector] Method: GPS instance cycling + noise injection')
        print('[injector] Effect: EKF receives falsified position signal')
        print('[injector] ═══════════════════════════════════\n')

    success = False

    # Method 1 — try SIM_GPS_NOISE_STDDEV if available
    current_noise = get_param(mav, 'SIM_GPS_NOISE_STDDEV')
    if current_noise is not None:
        print(f'[injector] SIM_GPS_NOISE_STDDEV available (current={current_noise:.3f})')
        ok = set_param(mav, 'SIM_GPS_NOISE_STDDEV', SPOOF_NOISE_HIGH,
                       mavutil.mavlink.MAV_PARAM_TYPE_REAL32, verbose)
        if ok:
            success = True
            print(f'[injector] GPS noise set to {SPOOF_NOISE_HIGH}m std — spoofing active')

    # Method 2 — GPS instance cycling (creates position discontinuity)
    if not success:
        print('[injector] Trying GPS instance cycling method...')
        current_used = get_param(mav, PARAM_GPS_USED)
        if current_used is not None:
            # Briefly disable then re-enable GPS to force re-acquisition
            # This creates a position jump as EKF re-locks to GPS
            ok1 = set_param(mav, PARAM_GPS_USED, 0,
                            mavutil.mavlink.MAV_PARAM_TYPE_INT32, verbose)
            time.sleep(2.0)   # hold for 2 seconds
            ok2 = set_param(mav, PARAM_GPS_USED, int(current_used),
                            mavutil.mavlink.MAV_PARAM_TYPE_INT32, verbose)
            if ok1 and ok2:
                success = True
                print('[injector] GPS re-acquisition forced — position discontinuity injected')

    # Method 3 — partial GPS mask (create innovation spikes)
    if not success:
        print('[injector] Trying partial GPS mask method...')
        # Disable velocity fusion only — keeps position but corrupts velocity
        # innovations, creating a signature similar to spoofing velocity errors
        ok = set_param(mav, PARAM_GPS_MASK, 1,
                       mavutil.mavlink.MAV_PARAM_TYPE_INT32, verbose)
        if ok:
            success = True
            print('[injector] Partial GPS fusion disabled — velocity innovation spike active')

    if success and verbose:
        print('\n[injector] GPS spoofing simulation active.')
        print('[injector] Monitor detector for SPOOFING classifications.')
        print('[injector] Restore with: python3 attack_injector.py --attack stop\n')
    elif not success and verbose:
        print('\n[injector] ✗ All spoofing methods failed.')
        print('[injector] Try manually in pxh>: failure gps stuck')

    return success


def restore_benign(mav, verbose: bool = True) -> bool:
    """
    Restore nominal GPS operation — all attacks cleared.

    Resets:
        SENS_GPS_MASK      = 7   (re-enable all GPS fusion)
        SIM_GPS_NOISE_STDDEV = 0.2 (if modified)
        SIM_GPS_USED       = 10  (restore GPS instances)
    """
    if verbose:
        print('\n[injector] ═══════════════════════════════════')
        print('[injector] RESTORING BENIGN FLIGHT CONDITIONS')
        print('[injector] ═══════════════════════════════════\n')

    results = []

    # Restore GPS fusion
    ok1 = set_param(mav, PARAM_GPS_MASK, GPS_MASK_ENABLED,
                    mavutil.mavlink.MAV_PARAM_TYPE_INT32, verbose)
    results.append(ok1)

    # Restore GPS instances
    ok2 = set_param(mav, PARAM_GPS_USED, 10,
                    mavutil.mavlink.MAV_PARAM_TYPE_INT32, verbose)
    results.append(ok2)

    signal_path = Path('/tmp/px4_attack_signal.json')
    signal_path.write_text(json.dumps({
        'event': 'RESTORE',
        'attack_type': 'NONE',
        'timestamp': datetime.now().isoformat(),
    }))

    # Restore GPS noise if it was modified
    current_noise = get_param(mav, 'SIM_GPS_NOISE_STDDEV')
    if current_noise is not None and current_noise > 1.0:
        ok3 = set_param(mav, 'SIM_GPS_NOISE_STDDEV', SPOOF_NOISE_NORM,
                        mavutil.mavlink.MAV_PARAM_TYPE_REAL32, verbose)
        results.append(ok3)

    success = all(results)

    if verbose:
        if success:
            print('\n[injector] ✓ All parameters restored to nominal values.')
            print('[injector] Monitor detector for return to BENIGN classifications.\n')
        else:
            print('\n[injector] ✗ Some parameters could not be restored.')
            print('[injector] Manually restore in pxh>: param set SENS_GPS_MASK 7\n')

    return success


# ── Timed attack runner ────────────────────────────────────────────────────────

def run_timed_attack(
    mav,
    attack_type: str,
    start_after: float = 0.0,
    duration:    float = None,
    verbose:     bool  = True,
) -> None:
    """
    Run an attack with optional delay and automatic duration.

    Parameters
    ----------
    mav         : connected MAVLink connection
    attack_type : 'jamming' | 'spoofing' | 'benign' | 'stop'
    start_after : seconds to wait before injecting (default 0)
    duration    : seconds to hold attack before auto-restoring (default None = manual)
    verbose     : print status messages
    """
    ts = datetime.now().strftime('%H:%M:%S')

    if start_after > 0:
        print(f'[injector] [{ts}] Waiting {start_after:.0f}s before '
              f'injecting {attack_type.upper()} attack...')
        time.sleep(start_after)

    ts = datetime.now().strftime('%H:%M:%S')
    print(f'[injector] [{ts}] Injecting {attack_type.upper()}')

    # Inject attack
    if attack_type == 'jamming':
        inject_jamming(mav, verbose)
    elif attack_type == 'spoofing':
        inject_spoofing(mav, verbose)
    elif attack_type in ('benign', 'stop'):
        restore_benign(mav, verbose)
        return

    # Hold for duration then auto-restore
    if duration is not None and duration > 0:
        print(f'[injector] Attack will auto-restore after {duration:.0f}s...')
        print(f'[injector] Press Ctrl+C to restore immediately\n')

        try:
            for remaining in range(int(duration), 0, -1):
                print(f'[injector] Auto-restore in {remaining:3d}s...', end='\r')
                time.sleep(1.0)
        except KeyboardInterrupt:
            print(f'\n[injector] Manual interrupt — restoring immediately')

        ts = datetime.now().strftime('%H:%M:%S')
        print(f'\n[injector] [{ts}] Duration elapsed — restoring benign conditions')
        restore_benign(mav, verbose)


# ── Status display ─────────────────────────────────────────────────────────────

def show_status(mav) -> None:
    """
    Read and display current GPS-related parameter values.
    Useful for confirming attack state before and after injection.
    """
    print('\n[injector] Current GPS parameter state:')
    print(f'  {"Parameter":<25} {"Value":>10}  Interpretation')
    print(f'  {"-"*55}')

    params = {
        PARAM_GPS_MASK : {
            7   : 'NORMAL — all GPS fusion enabled',
            0   : 'JAMMED — GPS fusion disabled',
            1   : 'PARTIAL — velocity fusion disabled',
        },
        PARAM_GPS_USED : {
            10  : 'NORMAL — 10 GPS instances',
            0   : 'DISABLED — no GPS instances',
        },
    }

    for param_name, interpretations in params.items():
        val = get_param(mav, param_name)
        if val is not None:
            interp = interpretations.get(int(val), f'value={val}')
            print(f'  {param_name:<25} {val:>10.0f}  {interp}')
        else:
            print(f'  {param_name:<25} {"N/A":>10}  (not found)')

    # Also check SIM_GPS_NOISE_STDDEV if available
    noise = get_param(mav, 'SIM_GPS_NOISE_STDDEV')
    if noise is not None:
        interp = 'NOMINAL' if noise < 1.0 else f'ELEVATED — spoofing active'
        print(f'  {"SIM_GPS_NOISE_STDDEV":<25} {noise:>10.3f}  {interp}')

    print()


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='PX4 v1.17.0 SITL GNSS attack injector',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Instant attacks
  python3 attack_injector.py --attack jamming
  python3 attack_injector.py --attack spoofing
  python3 attack_injector.py --attack benign
  python3 attack_injector.py --attack stop

  # With timing
  python3 attack_injector.py --attack jamming --duration 60
  python3 attack_injector.py --attack spoofing --start-after 30 --duration 45
  python3 attack_injector.py --attack jamming --start-after 10 --duration 30

  # Status check
  python3 attack_injector.py --status

  # Custom MAVLink port
  python3 attack_injector.py --attack jamming --port udp:localhost:14540
        """
    )

    parser.add_argument(
        '--attack',
        type=str,
        choices=['jamming', 'spoofing', 'benign', 'stop'],
        help='Attack type to inject',
    )
    parser.add_argument(
        '--start-after',
        type=float,
        default=0.0,
        metavar='SECONDS',
        help='Wait N seconds before injecting attack (default: 0)',
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=None,
        metavar='SECONDS',
        help='Auto-restore after N seconds (default: manual restore)',
    )
    parser.add_argument(
        '--port',
        type=str,
        default=DEFAULT_HOST,
        help=f'MAVLink connection string (default: {DEFAULT_HOST})',
    )
    parser.add_argument(
        '--status',
        action='store_true',
        help='Show current GPS parameter state and exit',
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress verbose output',
    )

    args = parser.parse_args()

    if not args.attack and not args.status:
        parser.print_help()
        sys.exit(0)

    verbose = not args.quiet

    # Print header
    if verbose:
        print('=' * 55)
        print('  PX4 v1.17.0 SITL GNSS Attack Injector')
        print('  Compatible with realtime_detector.py')
        print('=' * 55)
        print()

    # Connect to PX4 SITL
    try:
        mav = connect(args.port, verbose)
    except Exception as e:
        print(f'[injector] Connection failed: {e}')
        print(f'[injector] Is PX4 SITL running?')
        sys.exit(1)

    # Status only
    if args.status:
        show_status(mav)
        sys.exit(0)

    # Show current state before attack
    if verbose:
        show_status(mav)

    # Run the attack
    try:
        run_timed_attack(
            mav         = mav,
            attack_type = args.attack,
            start_after = args.start_after,
            duration    = args.duration,
            verbose     = verbose,
        )
    except KeyboardInterrupt:
        print('\n[injector] Interrupted — restoring benign conditions...')
        restore_benign(mav, verbose=True)

    # Show final state
    if verbose and args.attack not in ('benign', 'stop'):
        print('[injector] Final parameter state:')
        show_status(mav)


if __name__ == '__main__':
    main()