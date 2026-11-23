from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

SCRIPT_DIR = Path(__file__).resolve().parent
# Works if saved in notebooks/stride_estimator OR at repository root.
if (SCRIPT_DIR.parent / 'nov19_bags').is_dir():
    DEFAULT_BAGS_DIR = SCRIPT_DIR.parent / 'nov19_bags'
elif (SCRIPT_DIR / 'notebooks' / 'nov19_bags').is_dir():
    DEFAULT_BAGS_DIR = SCRIPT_DIR / 'notebooks' / 'nov19_bags'
else:
    DEFAULT_BAGS_DIR = SCRIPT_DIR.parent / 'nov19_bags'

K_ORIGINAL = 0.829
K_NEW = 0.668  # Calibrated using manasa_line2; NOT a validation result for that bag.
REFERENCE_DISTANCE_M = 20.0
CALIBRATION_BAG = 'manasa_line2'


def participant_for(name):
    if name.startswith('manasa_'):
        return 'Manasa'
    if name.startswith('lena'):
        return 'Lena'
    return 'Amber'  # Unnamed folders per team's naming convention.


def read_bag(bag_dir):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id='mcap'),
        rosbag2_py.ConverterOptions(
            input_serialization_format='cdr', output_serialization_format='cdr'
        ),
    )
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for name in ('/imu', '/tap'):
        if name not in topics:
            raise ValueError(f'Missing {name} topic')
    imu_type = get_message(topics['/imu'])
    tap_type = get_message(topics['/tap'])
    times, accel, taps = [], [], []
    while reader.has_next():
        topic, data, timestamp_ns = reader.read_next()
        if topic == '/imu':
            msg = deserialize_message(data, imu_type)
            a = msg.imu.linear_acceleration
            times.append(timestamp_ns * 1e-9)
            accel.append([a.x, a.y, a.z])
        elif topic == '/tap':
            # Consistent recording timestamps for IMU and tap messages.
            deserialize_message(data, tap_type)
            taps.append(timestamp_ns * 1e-9)
    if not times:
        raise ValueError('No IMU samples')
    order = np.argsort(times)
    return (np.asarray(times)[order], np.asarray(accel)[order],
            np.sort(np.asarray(taps, dtype=float)))


def estimate_bag(bag_dir):
    times, accel, taps = read_bag(bag_dir)
    if len(taps) < 2:
        raise ValueError(f'Only {len(taps)} taps; cannot segment strides')
    dt = np.diff(times)
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError('Invalid IMU timestamps')
    fs = 1.0 / np.median(dt)
    if fs <= 2:
        raise ValueError(f'Sampling rate too low: {fs:.2f} Hz')
    magnitude = np.linalg.norm(accel, axis=1)
    cutoff = min(8.0, 0.4 * fs)
    sos = butter(4, cutoff, btype='lowpass', fs=fs, output='sos')
    filtered = sosfiltfilt(sos, magnitude)

    rows, rejected = [], []
    for i, (start, end) in enumerate(zip(taps[:-1], taps[1:]), start=1):
        duration = end - start
        if not 0.5 <= duration <= 2.5:
            rejected.append((i, f'duration {duration:.3f}s'))
            continue
        values = filtered[(times >= start) & (times < end)]
        if len(values) < 5:
            rejected.append((i, 'fewer than 5 IMU samples'))
            continue
        maximum, minimum = float(values.max()), float(values.min())
        feature = (maximum - minimum) ** 0.25
        rows.append({
            'stride_number': i,
            'start_time_s': start - taps[0],
            'end_time_s': end - taps[0],
            'stride_time_s': duration,
            'acc_max_m_s2': maximum,
            'acc_min_m_s2': minimum,
            'delta_acc_m_s2': maximum - minimum,
            'weinberg_feature': feature,
            'stride_original_m': K_ORIGINAL * feature,
            'stride_new_m': K_NEW * feature,
        })
    df = pd.DataFrame(rows)
    return df, dict(times=times - taps[0], acceleration=filtered,
                    taps=taps - taps[0], fs=fs, n_imu=len(times),
                    n_taps=len(taps), rejected=rejected)


def make_plots(name, df, signals, output_dir):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df['stride_number'], df['stride_original_m'], 'o-', label=f'Original K={K_ORIGINAL}')
    ax.plot(df['stride_number'], df['stride_new_m'], 's-', label=f'New K={K_NEW}')
    ax.set(xlabel='Stride number', ylabel='Estimated stride length (m)',
           title=f'{name}: individual stride estimates')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f'{name}_stride_comparison.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(signals['times'], signals['acceleration'], linewidth=1)
    for t in signals['taps']:
        ax.axvline(t, color='red', alpha=0.22)
    ax.set(xlabel='Time relative to first tap (s)',
           ylabel='Filtered acceleration magnitude (m/s²)',
           title=f'{name}: acceleration and left heel strikes')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / f'{name}_acceleration_taps.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bags-dir', type=Path, default=DEFAULT_BAGS_DIR)
    parser.add_argument('--bag', help='Process just one bag folder, e.g. manasa_line2')
    parser.add_argument('--distance', type=float, default=REFERENCE_DISTANCE_M,
                        help='Measured full route length in meters (default: 20)')
    args = parser.parse_args()
    bags_dir = args.bags_dir.expanduser().resolve()
    if not bags_dir.is_dir():
        parser.error(f'Bag directory does not exist: {bags_dir}')
    if args.distance <= 0:
        parser.error('--distance must be positive')
    output_dir = SCRIPT_DIR / 'stride_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    bag_dirs = ([bags_dir / args.bag] if args.bag else
                sorted(p for p in bags_dir.iterdir() if p.is_dir()))
    summary = []
    print(f'Bag directory: {bags_dir}')
    print(f'Reference route distance: {args.distance:.2f} m')
    print('Note: predicted distances cover marked tap-to-tap intervals, not necessarily route endpoints.\n')

    for bag in bag_dirs:
        name = bag.name
        try:
            if not bag.is_dir():
                raise ValueError('Bag folder does not exist')
            df, signals = estimate_bag(bag)
            if df.empty:
                raise ValueError('No valid stride intervals')
            df.insert(0, 'bag', name)
            df.insert(1, 'participant', participant_for(name))
            df.to_csv(output_dir / f'{name}_strides.csv', index=False)
            make_plots(name, df, signals, output_dir)
            original = float(df['stride_original_m'].sum())
            new = float(df['stride_new_m'].sum())
            row = {
                'bag': name, 'participant': participant_for(name),
                'status': 'calibration' if name == CALIBRATION_BAG else 'test',
                'imu_samples': signals['n_imu'], 'taps': signals['n_taps'],
                'valid_strides': len(df), 'rejected_intervals': len(signals['rejected']),
                'mean_stride_time_s': df['stride_time_s'].mean(),
                'mean_stride_original_m': df['stride_original_m'].mean(),
                'mean_stride_new_m': df['stride_new_m'].mean(),
                'distance_original_m': original, 'distance_new_m': new,
                'reference_route_m': args.distance,
                'original_error_pct': abs(original - args.distance) / args.distance * 100,
                'new_error_pct': abs(new - args.distance) / args.distance * 100,
            }
            summary.append(row)
            print(f'{name:32} {len(df):2d} strides | '
                  f'original {original:6.2f} m ({row["original_error_pct"]:5.1f}%) | '
                  f'new {new:6.2f} m ({row["new_error_pct"]:5.1f}%)'
                  + (' [CALIBRATION]' if name == CALIBRATION_BAG else ''))
        except Exception as exc:
            summary.append({'bag': name, 'participant': participant_for(name),
                            'status': 'skipped', 'notes': str(exc)})
            print(f'{name:32} SKIPPED: {exc}')

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_dir / 'all_bags_summary.csv', index=False)
    tests = summary_df[summary_df['status'] == 'test'].copy()
    if not tests.empty:
        print('\nTEST-ONLY mean absolute route-level percentage differences:')
        print(f'  Original K={K_ORIGINAL}: {tests["original_error_pct"].mean():.2f}%')
        print(f'  New K={K_NEW}: {tests["new_error_pct"].mean():.2f}%')
        print('\nBy participant (test bags only):')
        print(tests.groupby('participant')[['original_error_pct', 'new_error_pct']]
              .agg(['mean', 'count']).round(2).to_string())
    print(f'\nSaved CSVs and PNG plots to: {output_dir}')
    print('Caution: all distances are route-level comparisons; endpoint/tap alignment matters.')
    print('The new K is calibrated on manasa_line2 and has not been independently optimized.')


if __name__ == '__main__':
    main()
