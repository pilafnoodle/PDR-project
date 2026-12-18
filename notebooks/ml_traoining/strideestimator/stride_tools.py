"""Shared tools for the stride-length notebooks.

- Reading nov19 bags and computing one feature row per stride (tap to tap).
- Leave-one-walk-out / leave-one-person-out evaluation of walk-distance predictions.
- Metrics and a standard performance report figure, so both notebooks are evaluated the same way.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# ── preprocessing settings ──
CUTOFF_HZ = 5.0                          # low-pass cutoff for ‖a‖ and ‖ω‖
MIN_STRIDE_S, MAX_STRIDE_S = 0.5, 2.5    # valid stride duration (rejects pauses / missed taps)
MIN_SAMPLES = 5

# ── labels: measured route length of each walk ──
DEFAULT_ROUTE_M = 20.0
MANHOLE_DIAMETER_IN = 26 + 3 / 16        # 26 3/16 in
SHOE_MARGIN_IN = 4.0                     # 4 in each side for shoe width
MANHOLE_LOOP_M = np.pi * (MANHOLE_DIAMETER_IN + 2 * SHOE_MARGIN_IN) * 0.0254
ROUTE_LENGTH_M = {                       # 20 m route + one loop around the manhole (assumed)
    'manhole': DEFAULT_ROUTE_M + MANHOLE_LOOP_M,
    'manasa_manhole': DEFAULT_ROUTE_M + MANHOLE_LOOP_M,
}

PERSON_COLORS = {'Amber': 'tab:blue', 'Lena': 'tab:orange', 'Manasa': 'tab:green'}

# ── unseen test session (never used for training or model choice) ──
NOV16_ROUTE_M = 48.77                    # football-field width, every nov16 walk
NOV16_PERSON = {'rosbag2_2026_11_16-14_40_01': 'Amber', 'rosbag2_2026_11_16-14_42_14': 'Amber',
                'rosbag2_2026_11_16-14_49_18': 'Lena', 'rosbag2_2026_11_16-14_50_49': 'Lena'}
STRIDE_FEATURES = ['weinberg_f', 'kim_f', 'scarlet_f', 'acc_std', 'cadence_hz', 'gyro_std',
                   'yaw_change_deg', 'yaw_path_deg']


def person_for(bag):
    if bag.startswith('manasa_'):
        return 'Manasa'
    if bag.startswith('lena'):
        return 'Lena'
    return 'Amber'


def route_length(bag):
    return ROUTE_LENGTH_M.get(bag, DEFAULT_ROUTE_M)


# ─────────────────────────── dataset ───────────────────────────

def read_bag(mcap_path):
    """Return IMU time, acceleration (N,3), gyro (N,3), yaw (deg) and sorted tap times."""
    from mcap_ros2.reader import read_ros2_messages
    t, acc, gyr, yaw, taps = [], [], [], [], []
    for m in read_ros2_messages(str(mcap_path)):
        if m.channel.topic == '/imu':
            r = m.ros_msg
            t.append(r.header.stamp.sec + r.header.stamp.nanosec * 1e-9)
            a, g = r.imu.linear_acceleration, r.imu.angular_velocity
            acc.append([a.x, a.y, a.z])
            gyr.append([g.x, g.y, g.z])
            yaw.append(float(r.raw.split(',')[1]))           # $VNYMR,yaw,pitch,roll,...
        elif m.channel.topic == '/tap':
            taps.append(m.ros_msg.stamp.sec + m.ros_msg.stamp.nanosec * 1e-9)
    t = np.asarray(t)
    order = np.argsort(t)
    return (t[order], np.asarray(acc)[order], np.asarray(gyr)[order],
            np.asarray(yaw)[order], np.sort(np.asarray(taps)))


def lowpass(x, fs, cutoff=CUTOFF_HZ):
    sos = butter(4, min(cutoff, 0.45 * fs), btype='low', fs=fs, output='sos')
    return sosfiltfilt(sos, x)


def stride_rows(bag, t, acc, gyr, yaw, taps):
    """One feature dict per valid stride (consecutive left-heel taps)."""
    fs = 1.0 / np.median(np.diff(t))
    a = lowpass(np.linalg.norm(acc, axis=1), fs)
    w = lowpass(np.linalg.norm(gyr, axis=1), fs)
    yaw_u = np.degrees(np.unwrap(np.radians(yaw)))          # remove ±180° jumps
    rows, rejected = [], 0
    for i, (s, e) in enumerate(zip(taps[:-1], taps[1:]), start=1):
        dur = e - s
        k = (t >= s) & (t < e)
        if not (MIN_STRIDE_S <= dur <= MAX_STRIDE_S) or k.sum() < MIN_SAMPLES:
            rejected += 1
            continue
        seg, gseg, yseg = a[k], w[k], yaw_u[k]
        rng = seg.max() - seg.min()
        rows.append({
            'bag': bag, 'person': person_for(bag), 'stride_number': i,
            'start_timestamp_s': s, 'end_timestamp_s': e,
            'start_time_s': s - taps[0], 'stride_time_s': dur,
            'weinberg_f': rng ** 0.25,
            'kim_f': np.mean(np.abs(seg - seg.mean())) ** (1 / 3),
            'scarlet_f': (seg.mean() - seg.min()) / rng if rng > 0 else np.nan,
            'acc_std': seg.std(),
            'cadence_hz': 1.0 / dur,
            'gyro_std': gseg.std(),
            'yaw_change_deg': abs(np.interp(e, t, yaw_u) - np.interp(s, t, yaw_u)),
            'yaw_end_deg': float(np.interp(e, t, yaw_u)),
            'yaw_path_deg': np.abs(np.diff(yseg)).sum(),
        })
    return rows, rejected, fs


def bag_strides(bag_dir):
    """Stride feature table for one bag folder (used for prediction on new recordings)."""
    bag_dir = Path(bag_dir)
    t, acc, gyr, yaw, taps = read_bag(next(bag_dir.glob('*.mcap')))
    if len(taps) < 2:
        raise ValueError(f'{bag_dir.name}: needs at least 2 taps, found {len(taps)}')
    rows, _, _ = stride_rows(bag_dir.name, t, acc, gyr, yaw, taps)
    return pd.DataFrame(rows)


def nov16_strides(nov16_dir):
    """Stride table of the unseen nov16 walks (48.77 m each), with person and route length."""
    parts = []
    for d in sorted(Path(nov16_dir).iterdir()):
        df = bag_strides(d)
        df['person'] = NOV16_PERSON[d.name]
        df['route_length_m'] = NOV16_ROUTE_M
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def plot_bag_strides(df, title, true_distance_m=None, color='tab:blue'):
    """Test-cell figure: stride lengths, cumulative distance, stride time, and the walked path from yaw."""
    t = df.start_timestamp_s - df.start_timestamp_s.iloc[0]
    dist = df.stride_length_m.cumsum()
    yaw_u = np.degrees(np.unwrap(np.radians(df.yaw_end_deg))) if 'yaw_end_deg' in df else None
    fig, ax = plt.subplots(2, 2, figsize=(18, 9))
    a = ax[0, 0]
    a.bar(df.stride_number, df.stride_length_m, color=color)
    a.axhline(df.stride_length_m.mean(), color='k', ls='--', lw=1, label=f'mean {df.stride_length_m.mean():.3f} m')
    a.set(xlabel='stride number', ylabel='stride length (m)', title='Estimated stride lengths')
    a.legend()
    a.grid(axis='y', alpha=0.3)
    a = ax[0, 1]
    a.plot(t + df.stride_time_s, dist, 'o-', color=color, ms=3, label=f'estimated {dist.iloc[-1]:.2f} m')
    if true_distance_m:
        a.axhline(true_distance_m, color='k', ls='--', label=f'true {true_distance_m:.2f} m')
        a.fill_between([0, (t + df.stride_time_s).max()], true_distance_m * 0.95, true_distance_m * 1.05,
                       color='gray', alpha=0.15, label='±5%')
    a.set(xlabel='time since first tap (s)', ylabel='distance (m)', title='Cumulative distance')
    a.legend()
    a.grid(alpha=0.3)
    a = ax[1, 0]
    a.plot(df.stride_number, df.stride_time_s, 'o-', color='tab:gray')
    a.set(xlabel='stride number', ylabel='stride time (s)', title='Stride duration (tap to tap)')
    a.grid(alpha=0.3)
    a = ax[1, 1]
    if yaw_u is not None:
        th = np.radians(yaw_u)
        x, y = np.concatenate([[0], (df.stride_length_m * np.sin(th)).cumsum()]), \
            np.concatenate([[0], (df.stride_length_m * np.cos(th)).cumsum()])
        a.plot(x, y, 'o-', color=color, ms=3)
        a.scatter([x[0]], [y[0]], color='tab:green', s=80, label='start', zorder=3)
        a.scatter([x[-1]], [y[-1]], color='tab:red', s=80, label='end', zorder=3)
        a.set(xlabel='x (m)', ylabel='y (m)', title='Path: stride lengths + VN-100 yaw', aspect='equal')
        a.legend()
    else:
        a.axis('off')
    a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def build_dataset(bags_dir, strides_csv, walks_csv):
    """Read every bag, write stride_dataset.csv (one row per stride) and walk_dataset.csv."""
    all_rows, walks = [], []
    for d in sorted(p for p in Path(bags_dir).iterdir() if p.is_dir()):
        mcap = next(d.glob('*.mcap'), None)
        if mcap is None:
            continue
        t, acc, gyr, yaw, taps = read_bag(mcap)
        if len(taps) < 2:
            print(f'{d.name:32s} skipped: {len(taps)} taps')
            continue
        rows, rejected, fs = stride_rows(d.name, t, acc, gyr, yaw, taps)
        route = route_length(d.name)
        for r in rows:
            r['route_length_m'] = route
            r['walk_avg_stride_m'] = route / len(rows)
        all_rows += rows
        yaw_u = np.degrees(np.unwrap(np.radians(yaw)))
        walks.append({'bag': d.name, 'person': person_for(d.name), 'route_length_m': route,
                      'taps': len(taps), 'strides': len(rows), 'rejected_intervals': rejected,
                      'sample_rate_hz': fs, 'net_yaw_change_deg': abs(yaw_u[-1] - yaw_u[0])})
        print(f'{d.name:32s} taps={len(taps):3d} strides={len(rows):3d} rejected={rejected} '
              f'route={route:.2f} m  fs={fs:.1f} Hz')
    Path(strides_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(strides_csv, index=False)
    pd.DataFrame(walks).to_csv(walks_csv, index=False)
    print(f'\nSaved {strides_csv}\nSaved {walks_csv}')


# ─────────────────────────── evaluation ───────────────────────────
# A model is given as fit_predict(train_bags, test_bags) -> predicted walk distances (m) for test_bags.

def cross_validate(walks, fit_predict, by):
    """by='bag': leave-one-walk-out; by='person': leave-one-person-out. walks: indexed by bag."""
    groups = walks['person'] if by == 'person' else pd.Series(walks.index, index=walks.index)
    out = []
    for g in groups.unique():
        test = list(groups.index[groups == g])
        train = list(groups.index[groups != g])
        for b, p in zip(test, np.asarray(fit_predict(train, test), dtype=float)):
            out.append({'bag': b, 'person': walks.loc[b, 'person'],
                        'true_m': walks.loc[b, 'route_length_m'], 'pred_m': p})
    return _finish(pd.DataFrame(out))


def training_fit(walks, fit_predict):
    """Fit on all walks and predict the same walks (in-sample) — for the overfitting check."""
    bags = list(walks.index)
    pred = np.asarray(fit_predict(bags, bags), dtype=float)
    return _finish(pd.DataFrame({'bag': bags, 'person': walks.loc[bags, 'person'].values,
                                 'true_m': walks.loc[bags, 'route_length_m'].values, 'pred_m': pred}))


def _finish(df):
    df['err_m'] = df.pred_m - df.true_m
    df['ape_%'] = df.err_m.abs() / df.true_m * 100
    return df


def metrics(df):
    """Distance metrics over a set of walk predictions."""
    e, ape = df.err_m, df['ape_%']
    return {'MAE_m': e.abs().mean(), 'RMSE_m': np.sqrt((e ** 2).mean()), 'bias_m': e.mean(),
            'MAPE_%': ape.mean(), 'median_APE_%': ape.median(), 'worst_APE_%': ape.max(),
            'within_5%_of_walks': (ape <= 5).mean() * 100}


def learning_curve(walks, fit_predict, sizes=None, repeats=10, seed=0):
    """Train on random subsets of n walks, test on the remaining walks. Returns mean/std MAPE per n."""
    rng = np.random.default_rng(seed)
    bags = np.array(walks.index)
    sizes = sizes or list(range(4, len(bags)))
    rows = []
    for n in sizes:
        for _ in range(repeats):
            train = list(rng.choice(bags, n, replace=False))
            test = [b for b in bags if b not in train]
            tr = np.asarray(fit_predict(train, train), dtype=float)
            te = np.asarray(fit_predict(train, test), dtype=float)
            ytr = walks.loc[train, 'route_length_m'].to_numpy()
            yte = walks.loc[test, 'route_length_m'].to_numpy()
            rows.append({'n_train_walks': n,
                         'train_MAPE_%': np.mean(np.abs(tr - ytr) / ytr) * 100,
                         'test_MAPE_%': np.mean(np.abs(te - yte) / yte) * 100})
    return pd.DataFrame(rows).groupby('n_train_walks').agg(['mean', 'std'])


def evaluate_model(name, walks, fit_predict, with_learning_curve=True, extra_panel=None, show=True):
    """Run all evaluations for one model, print the metrics and draw the report figure.

    extra_panel(ax, result) may draw a notebook-specific 6th panel.
    Returns a dict with the per-walk predictions and metrics.
    """
    res = {'name': name,
           'train': training_fit(walks, fit_predict),
           'walk': cross_validate(walks, fit_predict, 'bag'),
           'person': cross_validate(walks, fit_predict, 'person')}
    res['metrics'] = pd.DataFrame({
        'training fit (in-sample)': metrics(res['train']),
        'leave-one-walk-out': metrics(res['walk']),
        'leave-one-person-out (new walker)': metrics(res['person']),
    }).T
    res['per_person'] = pd.DataFrame({
        'walk-out MAPE_%': res['walk'].groupby('person')['ape_%'].mean(),
        'person-out MAPE_%': res['person'].groupby('person')['ape_%'].mean(),
        'person-out bias_m': res['person'].groupby('person')['err_m'].mean(),
    })
    res['lc'] = learning_curve(walks, fit_predict) if with_learning_curve else None
    if show:
        print('=' * 100)
        print(name)
        print('=' * 100)
        print(res['metrics'].round(3).to_string())
        gap = res['metrics'].loc['leave-one-person-out (new walker)', 'MAPE_%'] - \
            res['metrics'].loc['training fit (in-sample)', 'MAPE_%']
        print(f'\nOverfitting gap (new-walker MAPE − training MAPE): {gap:.2f} percentage points')
        print('\nPer person:')
        print(res['per_person'].round(3).to_string())
        plot_report(res, extra_panel)
    return res


def plot_report(res, extra_panel=None):
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    p = res['person']

    # 1. predicted vs true (new walker)
    a = ax[0, 0]
    lo, hi = min(p.true_m.min(), p.pred_m.min()) - 1, max(p.true_m.max(), p.pred_m.max()) + 1
    xs = np.linspace(lo, hi, 2)
    a.fill_between(xs, xs * 0.95, xs * 1.05, color='gray', alpha=0.15, label='±5%')
    a.plot(xs, xs, 'k--', lw=1, label='perfect')
    for person, g in p.groupby('person'):
        a.scatter(g.true_m, g.pred_m, s=60, color=PERSON_COLORS.get(person), label=person, alpha=0.8)
    a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel='True distance (m)', ylabel='Predicted distance (m)',
          title='Predicted vs true (leave-one-person-out)')
    a.legend(fontsize=8); a.grid(alpha=0.3)

    # 2. signed error per walk (new walker)
    a = ax[0, 1]
    ps = p.sort_values(['person', 'bag'])
    a.bar(range(len(ps)), ps.err_m, color=[PERSON_COLORS.get(x) for x in ps.person])
    a.axhline(0, color='k', lw=0.8)
    a.set_xticks(range(len(ps)), ps.bag, rotation=75, ha='right', fontsize=8)
    a.set(ylabel='Predicted − true (m)', title='Error per walk (leave-one-person-out)')
    a.grid(axis='y', alpha=0.3)

    # 3. error distribution: training vs held-out (overfitting check)
    a = ax[0, 2]
    data = [res['train']['ape_%'], res['walk']['ape_%'], res['person']['ape_%']]
    a.boxplot(data, showmeans=True)
    a.set_xticks([1, 2, 3], ['training fit', 'held-out walk', 'held-out person'])
    a.set(ylabel='Absolute % error', title='Error distribution (gap = overfitting)')
    a.grid(axis='y', alpha=0.3)

    # 4. per-person MAPE
    a = ax[1, 0]
    res['per_person'][['walk-out MAPE_%', 'person-out MAPE_%']].plot.bar(ax=a, rot=0)
    a.set(ylabel='Mean absolute % error', xlabel='', title='Error by person')
    a.grid(axis='y', alpha=0.3)

    # 5. learning curve
    a = ax[1, 1]
    lc = res['lc']
    if lc is not None:
        x = lc.index
        for col, color, label in [('train_MAPE_%', 'tab:red', 'Train'), ('test_MAPE_%', 'tab:blue', 'Test')]:
            mu, sd = lc[(col, 'mean')], lc[(col, 'std')].fillna(0)
            a.plot(x, mu, 'o-', color=color, label=label)
            a.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15)
        a.set(xlabel='Number of training walks', ylabel='MAPE (%)',
              title='Learning curve (test = remaining walks)')
        a.legend()
    else:
        a.text(0.5, 0.5, 'learning curve skipped', ha='center', va='center', transform=a.transAxes)
    a.grid(alpha=0.3)

    # 6. notebook-specific panel
    if extra_panel is not None:
        extra_panel(ax[1, 2], res)
    else:
        ax[1, 2].axis('off')

    fig.suptitle(res['name'], fontsize=15)
    plt.tight_layout()
    plt.show()


def plot_comparison(results):
    """results: dict name -> evaluate_model() output. Bar chart of held-out errors."""
    rows = {n: {'held-out walk': r['metrics'].loc['leave-one-walk-out', 'MAPE_%'],
                'held-out person': r['metrics'].loc['leave-one-person-out (new walker)', 'MAPE_%'],
                'worst (person)': r['metrics'].loc['leave-one-person-out (new walker)', 'worst_APE_%'],
                'training fit': r['metrics'].loc['training fit (in-sample)', 'MAPE_%']}
            for n, r in results.items()}
    df = pd.DataFrame(rows).T.sort_values('held-out person')
    fig, ax = plt.subplots(1, 2, figsize=(19, max(4, 0.55 * len(df) + 2)))
    df[['training fit', 'held-out walk', 'held-out person']].plot.barh(ax=ax[0])
    ax[0].invert_yaxis()
    ax[0].set(xlabel='Mean absolute % error (MAPE)', title='Mean error: training vs held-out')
    ax[0].grid(axis='x', alpha=0.3)
    df[['worst (person)']].plot.barh(ax=ax[1], color='tab:red', legend=False)
    ax[1].invert_yaxis()
    ax[1].set(xlabel='Worst-case % error', title='Worst walk, leave-one-person-out')
    ax[1].grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()
    return df
