"""Recreate the 500k diagnostic figure from saved checkpoints."""
import csv
from pathlib import Path
from cartpole_dqn_comparison import plot

directory = Path('cartpole_dqn_500k')
with (directory / 'checkpoints.csv').open(newline='') as f:
    data = list(csv.DictReader(f))
for row in data:
    row['training_seed'] = int(row['training_seed'])
    row['environment_steps'] = int(row['environment_steps'])
    for key in ('checkpoint_mean_return', 'mean_abs_td_error'):
        row[key] = float(row[key]) if row[key] else None
plot(data, directory)
print('Wrote', directory / 'dqn_learning_diagnostics.png')
