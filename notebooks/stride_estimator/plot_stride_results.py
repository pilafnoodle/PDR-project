from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / 'stride_results'
CSV_PATH = RESULTS / 'all_bags_summary.csv'
K_ORIGINAL = 0.829
K_NEW = 0.668
CALIBRATION_BAG = 'manasa_line2'

if not CSV_PATH.exists():
    raise FileNotFoundError(f'Cannot find summary CSV: {CSV_PATH}')

df = pd.read_csv(CSV_PATH)
required = [
    'bag', 'participant', 'valid_strides', 'distance_original_m',
    'distance_new_m', 'reference_route_m',
    'original_error_pct', 'new_error_pct'
]
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f'Missing CSV columns: {missing}\nFound: {list(df.columns)}')

for col in required[2:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df['bag'] = df['bag'].astype(str).str.strip()
df['participant'] = df['participant'].astype(str).str.strip()

# Filter by usable numerical output rather than an assumed status label.
test = df.loc[df['bag'] != CALIBRATION_BAG].copy()
test = test.dropna(subset=[
    'valid_strides', 'distance_original_m', 'distance_new_m',
    'reference_route_m', 'original_error_pct', 'new_error_pct'
])
test = test.loc[(test['valid_strides'] > 0) & (test['reference_route_m'] > 0)].copy()
test = test.replace([np.inf, -np.inf], np.nan).dropna(subset=[
    'distance_original_m', 'distance_new_m', 'original_error_pct', 'new_error_pct'
])

if test.empty:
    print('Status values:', df['status'].value_counts(dropna=False).to_string() if 'status' in df else '(no status column)')
    print(df[['bag', 'valid_strides', 'distance_original_m', 'distance_new_m']].to_string(index=False))
    raise ValueError('No valid test recordings found. Check the summary CSV values.')

print(f'Total test recordings: {len(test)}')
orig_mean = test['original_error_pct'].mean()
new_mean = test['new_error_pct'].mean()
print(f'Original mean absolute route error: {orig_mean:.2f}%')
print(f'Recalibrated mean absolute route error: {new_mean:.2f}%')

# 1. Overall calibration comparison.
fig, ax = plt.subplots(figsize=(8, 5))
vals = [orig_mean, new_mean]
bars = ax.bar([f'Original\nK = {K_ORIGINAL}', f'Recalibrated\nK = {K_NEW}'], vals, color=['#E76F51', '#2A9D8F'], width=0.55)
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + max(vals)*0.02, f'{val:.2f}%', ha='center', fontweight='bold')
ax.set_ylabel('Mean absolute route-distance error (%)')
ax.set_title(f'Weinberg calibration comparison (n={len(test)} test recordings)')
ax.set_ylim(0, max(vals)*1.2)
ax.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'calibration_comparison.png', dpi=300)
plt.close(fig)

# 2. Predicted vs measured route distance.
test = test.sort_values('bag').reset_index(drop=True)
x = np.arange(len(test))
fig, ax = plt.subplots(figsize=(15, 7))
ax.plot(x, test['distance_original_m'], 'o-', label=f'Original K = {K_ORIGINAL}')
ax.plot(x, test['distance_new_m'], 's-', label=f'Recalibrated K = {K_NEW}')
ax.plot(x, test['reference_route_m'], 'k--', linewidth=2, label='Measured route distance')
ax.set_xticks(x, test['bag'], rotation=65, ha='right')
ax.set_ylabel('Route distance (m)')
ax.set_title('Estimated vs measured walking distance')
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'distance_comparison.png', dpi=300)
plt.close(fig)

# 3. Participant-level error comparison.
grouped = test.groupby('participant', sort=True)[['original_error_pct', 'new_error_pct']].mean()
fig, ax = plt.subplots(figsize=(9, 6))
grouped.plot.bar(ax=ax, color=['#E76F51', '#2A9D8F'], width=0.65)
ax.set_xlabel('Participant')
ax.set_ylabel('Mean absolute route-distance error (%)')
ax.set_title('Route-distance error by participant')
ax.legend([f'Original K = {K_ORIGINAL}', f'Recalibrated K = {K_NEW}'])
ax.tick_params(axis='x', rotation=0)
ax.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'participant_comparison.png', dpi=300)
plt.close(fig)

# 4. Recording-level absolute percentage errors.
sorted_test = test.sort_values('new_error_pct').reset_index(drop=True)
x = np.arange(len(sorted_test))
w = 0.38
fig, ax = plt.subplots(figsize=(16, 7))
ax.bar(x-w/2, sorted_test['original_error_pct'], width=w, label='Original', color='#E76F51')
ax.bar(x+w/2, sorted_test['new_error_pct'], width=w, label='Recalibrated', color='#2A9D8F')
ax.set_xticks(x, sorted_test['bag'], rotation=70, ha='right')
ax.set_ylabel('Absolute route-distance error (%)')
ax.set_title('Error for each test recording')
ax.legend()
ax.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'recording_error_comparison.png', dpi=300)
plt.close(fig)

# 5. Valid stride count vs route-distance error.
fig, ax = plt.subplots(figsize=(9, 6))
for person, group in test.groupby('participant'):
    ax.scatter(group['valid_strides'], group['new_error_pct'], s=85, alpha=0.8, label=person)
ax.set_xlabel('Number of valid stride intervals')
ax.set_ylabel('Recalibrated absolute route-distance error (%)')
ax.set_title('Stride count vs route-distance error')
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'stride_count_vs_error.png', dpi=300)
plt.close(fig)

print('\nParticipant comparison:')
print(grouped.round(2).to_string())
print('\nPlots saved to:', RESULTS)
for name in ('calibration_comparison.png', 'distance_comparison.png', 'participant_comparison.png', 'recording_error_comparison.png', 'stride_count_vs_error.png'):
    print(' -', name)
print('\nNote: These are route-level errors, not ground-truth individual stride errors.')
