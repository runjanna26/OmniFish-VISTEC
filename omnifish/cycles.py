"""Cut OmniFish recordings into tail-beat cycles and save them as ONE JSON file per trial (for NN training).

Cycles are cut with OnlineGaitSegmenter (gait_cycle_cut.py): a new cycle starts at every
rising zero-crossing of the reference signal. The reference is the COMMANDED tail wave around
its center (target angle - center), the counterpart of the CPG signal used in the walking
projects. The partial cycles before the first and after the last crossing are dropped.

Recording data layout (as loaded by the GUI): rows of t, target_deg, actual_deg, velocity_raw, current_mA

JSON layout (<recording>/<trial>_cycles.json):
    {
      "format": "omnifish-cycles-v1", "trial": ..., "label": "water", "source": ...,
      "points_per_cycle": 100,            # 0 = raw samples (cycles then differ in length)
      "columns": ["phase_pct", "t_s", "target_angle_deg", ...],
      "cut": ..., "center_deg": 87.0, "n_cycles": 14,
      "cycles": [
        {"cycle": 1, "start_s": 0.67, "period_s": 0.66, "samples": 67,
         "data": {"phase_pct": [...], "t_s": [...], "target_angle_deg": [...], ...}},
        ...
      ]
    }
Load for training with load_cycles() / load_dataset() below.
"""
import glob
import json
import os
import re

import numpy as np

from .gait_cycle_cut import OnlineGaitSegmenter
from .paths import long_path, replace_file
from .waveforms import ZERO_SNAP

FORMAT = 'omnifish-cycles-v1'
VELOCITY_RPM_PER_UNIT = 0.229
CYCLE_COLUMNS = ['phase_pct', 't_s', 'target_angle_deg', 'actual_angle_deg', 'velocity_rpm', 'current_ma']
# Added when the recording has impedance data (data columns 5-9: K, D, F, tau, goal current)
IMPEDANCE_COLUMNS = ['stiffness_k', 'damping_d', 'feedforward_f', 'torque_cmd_nm', 'goal_current_ma']
MIN_SAMPLES = 5     # ignore "cycles" shorter than this (e.g. noise around a zero-amplitude command)
CUT_RULE = ('rising zero-crossing of (target_angle_deg - center_deg), values within 1 % of the '
            'amplitude count as 0, OnlineGaitSegmenter')


def _center(data):
    target = data[:, 1]
    return 0.5 * (target.max() + target.min())   # = center angle for a symmetric sine / CPG


def cut_cycles(data, min_samples=MIN_SAMPLES):
    """Returns a list of raw cycles, each an (n, 5) array with the recording's columns."""
    if len(data) < 2:
        return []
    target = data[:, 1]
    reference = target - _center(data)
    # same zero-snap as the controller's CycleCounter: values within 1 % of the amplitude count as
    # 0, so the first sample (the wave starts at the center) is never taken as a crossing
    reference[np.abs(reference) < ZERO_SNAP * 0.5 * (target.max() - target.min())] = 0.0
    segmenter = OnlineGaitSegmenter()
    cycles = []
    for row, reference in zip(data, reference):
        cycle = segmenter.add_data_point(float(reference), row)
        if cycle is not None and len(cycle) >= min_samples:
            cycles.append(cycle)
    return cycles


def has_impedance(data):
    """True if the recording logged the muscle model's K, D, F, tau, goal current."""
    return data.shape[1] >= 10 and bool(np.isfinite(data[:, 5:10]).all())


def columns_for(data):
    return CYCLE_COLUMNS + (IMPEDANCE_COLUMNS if has_impedance(data) else [])


def cycle_table(cycle, points=100, impedance=False):
    """One cycle as CYCLE_COLUMNS (+ IMPEDANCE_COLUMNS). points > 0: resampled to that many points
    (OnlineGaitSegmenter.normalize_cycle); points = 0: the raw samples."""
    columns = [cycle[:, 0], cycle[:, 1], cycle[:, 2], cycle[:, 3] * VELOCITY_RPM_PER_UNIT, cycle[:, 4]]
    if impedance:
        columns += [cycle[:, i] for i in range(5, 10)]
    features = np.column_stack(columns)
    if points:
        features = OnlineGaitSegmenter.normalize_cycle(features, num_points=points)
    phase = np.linspace(0.0, 100.0, len(features))
    return np.column_stack([phase, features])


def trial_label(trial_name):
    """'water_sine_amp30_...' -> 'water' (the GUI's Label field)"""
    return trial_name.split('_', 1)[0]


def safe_name(name):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('_')


def cycles_json_path(recording_path, trial_name):
    """<recording folder>/<trial>_cycles.json, or <trial>_cycles.json next to a loose CSV recording."""
    recording_path = os.path.normpath(recording_path)
    if recording_path.endswith('.db3'):
        recording_path = os.path.dirname(recording_path)
    folder = recording_path if os.path.isdir(long_path(recording_path)) else os.path.dirname(recording_path)
    return os.path.join(folder, f'{safe_name(trial_name)}_cycles.json')


def export_cycles(trial_name, data, json_path, points=100, cycles=None, source=''):
    """Writes all cycles of one trial into json_path. Returns the number of cycles."""
    cycles = cut_cycles(data) if cycles is None else cycles
    impedance = has_impedance(data)
    columns = columns_for(data)
    header = dict(format=FORMAT, trial=trial_name, label=trial_label(trial_name), source=source,
                  points_per_cycle=int(points), columns=columns, cut=CUT_RULE,
                  center_deg=round(float(_center(data)), 4) if len(data) else None,
                  control=('muscle' if impedance and np.any(data[:, 9] != 0) else 'position'),
                  n_cycles=len(cycles))
    entries = []
    for number, cycle in enumerate(cycles, start=1):
        table = cycle_table(cycle, points, impedance)
        entries.append(dict(
            cycle=number, start_s=round(float(cycle[0, 0]), 4),
            period_s=round(float(cycle[-1, 0] - cycle[0, 0]), 4), samples=len(cycle),
            data={name: [float(f'{v:.6g}') for v in table[:, i]] for i, name in enumerate(columns)}))

    # Header fields one per line, then one line per cycle: valid JSON that stays readable
    lines = ['{'] + [f'  {json.dumps(k)}: {json.dumps(v)},' for k, v in header.items()]
    lines.append('  "cycles": [')
    lines.append(',\n'.join('    ' + json.dumps(e, separators=(',', ':')) for e in entries))
    lines += ['  ]', '}']
    os.makedirs(long_path(os.path.dirname(json_path) or '.'), exist_ok=True)
    target = long_path(json_path)
    tmp = target + '.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        replace_file(tmp, target)   # never leave a half-written file; retried while Windows locks it
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return len(cycles)


# ---------------------------------------------------------------- loading (for training)
def load_cycles(json_path, columns=None):
    """Returns (X, meta). X: (n_cycles, points, n_features) array if all cycles have the same
    length (resampled export), else a list of (n_i, n_features) arrays (raw export).
    columns: which features to stack (default: all except phase_pct)."""
    with open(long_path(json_path), encoding='utf-8') as f:
        meta = json.load(f)
    columns = columns or [c for c in meta['columns'] if c != 'phase_pct']
    cycles = [np.column_stack([c['data'][name] for name in columns]) for c in meta['cycles']]
    if cycles and len({len(c) for c in cycles}) == 1:
        return np.stack(cycles), meta
    return cycles, meta


def load_dataset(pattern, columns=None):
    """Stacks every *_cycles.json matching the glob pattern (resampled exports only).
    columns: features to stack; default = the columns every file has (minus phase_pct), so
    position-control and muscle-control recordings can be mixed.
    Returns X (N, points, features), labels (N,) of str, trials (N,) of str, columns used."""
    paths = sorted(glob.glob(pattern, recursive=True))
    if columns is None and paths:
        common = None
        for path in paths:
            with open(long_path(path), encoding='utf-8') as f:
                names = [c for c in json.load(f)['columns'] if c != 'phase_pct']
            common = names if common is None else [c for c in common if c in names]
        columns = common
    xs, labels, trials = [], [], []
    for path in paths:
        x, meta = load_cycles(path, columns)
        if isinstance(x, list):
            raise ValueError(f'{path} holds raw (unequal-length) cycles; export with points > 0')
        if len(x) == 0:
            continue
        xs.append(x)
        labels += [meta['label']] * len(x)
        trials += [meta['trial']] * len(x)
    if not xs:
        return np.empty((0, 0, 0)), np.array([]), np.array([]), columns or []
    return np.concatenate(xs), np.array(labels), np.array(trials), columns
