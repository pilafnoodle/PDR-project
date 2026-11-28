from pathlib import Path
import pandas as pd

results = Path(__file__).resolve().parent / 'stride_results'
files = sorted(results.rglob('*_strides.csv'))  # rglob also searches subfolders
if not files:
    raise FileNotFoundError(f'No *_strides.csv files under {results}')
print(f'Found {len(files)} files')

strides = pd.concat((pd.read_csv(f).assign(source_file=f.name) for f in files),
                    ignore_index=True)
print('Columns:', list(strides.columns))

needed = {'participant', 'weinberg_feature'}
missing = needed - set(strides.columns)
if missing:
    raise ValueError(f'Missing columns {missing}. These files may not come from the stride estimator.')

per_person = strides.groupby('participant')['weinberg_feature'].agg(['mean', 'std', 'count'])
print(per_person.round(4))