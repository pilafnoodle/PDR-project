from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K_ORIGINAL = 0.829
K_GLOBAL = 0.668
DEFAULT_CALIBRATION = {'Manasa': 'manasa_line2', 'Lena': 'lena', 'Amber': 'around_dock'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=Path(__file__).resolve().parent / 'stride_results')
    p.add_argument('--manasa-bag', default=DEFAULT_CALIBRATION['Manasa'])
    p.add_argument('--lena-bag', default=DEFAULT_CALIBRATION['Lena'])
    p.add_argument('--amber-bag', default=DEFAULT_CALIBRATION['Amber'])
    args = p.parse_args()
    results = args.results_dir.expanduser().resolve()
    csv_path = results / 'all_bags_summary.csv'
    if not csv_path.is_file():
        p.error(f'Cannot find {csv_path}. Run individual_stride_estimator.py first.')
    df = pd.read_csv(csv_path)
    required = ['bag', 'participant', 'valid_strides', 'distance_original_m', 'reference_route_m']
    missing = [c for c in required if c not in df.columns]
    if missing:
        p.error(f'Missing CSV columns: {missing}')
    for col in ['valid_strides', 'distance_original_m', 'reference_route_m']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['bag'] = df['bag'].astype(str).str.strip()
    df['participant'] = df['participant'].astype(str).str.strip()
    df = df.loc[(df['valid_strides'] > 0) & (df['distance_original_m'] > 0) &
                (df['reference_route_m'] > 0)].copy()
    if df.empty:
        p.error('No valid recordings with distance and reference data.')
    selections = {'Manasa': args.manasa_bag, 'Lena': args.lena_bag, 'Amber': args.amber_bag}
    calibrated = []
    for person, bag in selections.items():
        match = df.loc[(df['participant'] == person) & (df['bag'] == bag)]
        if len(match) != 1:
            choices = df.loc[df['participant'] == person, 'bag'].tolist()
            p.error(f'Calibration bag {bag!r} not found uniquely for {person}. Available: {choices}')
        row = match.iloc[0]
        # D_original = K_original * sum_i feature_i
        # Therefore K_person = K_original * measured_distance / D_original
        k_person = K_ORIGINAL * row['reference_route_m'] / row['distance_original_m']
        calibrated.append({'participant': person, 'calibration_bag': bag,
                           'k_personal': k_person, 'calibration_distance_m': row['reference_route_m'],
                           'original_calibration_prediction_m': row['distance_original_m']})
    k_df = pd.DataFrame(calibrated)
    k_map = k_df.set_index('participant')['k_personal'].to_dict()

    # Evaluate on recordings not used for ANY personalized calibration.
    test = df.loc[~df['bag'].isin(selections.values())].copy()
    test = test.loc[test['participant'].isin(k_map)].copy()
    if test.empty:
        p.error('No held-out test recordings remain.')
    test['k_personal'] = test['participant'].map(k_map)
    test['distance_global_m'] = test['distance_original_m'] * (K_GLOBAL / K_ORIGINAL)
    test['distance_personal_m'] = test['distance_original_m'] * (test['k_personal'] / K_ORIGINAL)
    for label, column in [('original', 'distance_original_m'),
                          ('global', 'distance_global_m'),
                          ('personal', 'distance_personal_m')]:
        test[f'{label}_error_pct'] = 100 * (test[column] - test['reference_route_m']).abs() / test['reference_route_m']

    results.mkdir(parents=True, exist_ok=True)
    k_df.to_csv(results / 'personalized_k_values.csv', index=False)
    test.to_csv(results / 'personalized_k_test_results.csv', index=False)

    metrics = ['original_error_pct', 'global_error_pct', 'personal_error_pct']
    overall = test[metrics].mean()
    print('\nCALIBRATION (one recording per person but excluded from testing)')
    print(k_df.to_string(index=False, formatters={'k_personal': '{:.4f}'.format}))
    print(f'\nHELD-OUT TESTS: {len(test)} recordings')
    print(f'Original K={K_ORIGINAL:.3f}: {overall.iloc[0]:.2f}% mean absolute route error')
    print(f'Global   K={K_GLOBAL:.3f}: {overall.iloc[1]:.2f}% mean absolute route error')
    print(f'Personal K values:  {overall.iloc[2]:.2f}% mean absolute route error')
    print('\nBy participant (test recordings only):')
    print(test.groupby('participant')[metrics].agg(['mean', 'count']).round(2).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    values = overall.to_numpy()
    bars = ax.bar(['Original K', 'Global K', 'Personal K'], values)
    for bar, v in zip(bars, values):
        ax.annotate(f'{v:.2f}%', (bar.get_x() + bar.get_width()/2, v),
                    xytext=(0, 4), textcoords='offset points', ha='center')
    ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
    ax.set_ylabel('Mean absolute route-distance error (%)')
    ax.set_title(f'Weinberg calibration comparison ({len(test)} held-out bags)')
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(results / 'personalized_k_overall.png', dpi=200)
    plt.close(fig)

    grouped = test.groupby('participant')[metrics].mean()
    ax = grouped.plot(kind='bar', figsize=(9, 5), rot=0)
    ax.set_ylabel('Mean absolute route-distance error (%)')
    ax.set_title('Calibration methods by participant (held-out recordings)')
    ax.legend(['Original K', 'Global K', 'Personal K'])
    ax.grid(axis='y', alpha=0.2)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(results / 'personalized_k_by_participant.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(11, len(test) * 0.7), 5))
    x = np.arange(len(test))
    ax.plot(x, test['reference_route_m'], 'k--', label='Measured route')
    ax.plot(x, test['distance_global_m'], 'o-', label='Global K')
    ax.plot(x, test['distance_personal_m'], 's-', label='Personal K')
    ax.set_xticks(x, test['bag'], rotation=70, ha='right')
    ax.set_ylabel('Distance (m)')
    ax.set_title('Predicted vs measured distance (held-out recordings)')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results / 'personalized_k_distances.png', dpi=200)
    plt.close(fig)
    print(f'\nSaved CSVs and 3 plots to: {results}')
    print('Note: these are route-level errors, not measured per-stride errors.')
    print('Check that measured route endpoints align with first/last heel-strike taps.')


if __name__ == '__main__':
    main()
