"""Recording runs to CSV, and loading recordings back.

Each recording is a folder <name>_ddmmyyyy_hhmmss/ holding <name>_ddmmyyyy_hhmmss.csv (one row per
control-loop step) and, once cut, <trial>_cycles.json (see cycles.py). Recordings made by the
earlier ROS 2 version have the same folder layout plus a .db3 bag, and are read through their CSV.
"""
import csv
import os
import threading
import time
from datetime import datetime

import numpy as np

from .paths import files_ending, long_path

CSV_HEADER = ['Time (s)', 'Target Angle (deg)', 'Actual Angle (deg)', 'Velocity (raw)',
              'Current (mA)', 'Frequency (Hz)', 'phi (rad/step)',
              # impedance (muscle model); 0 in position control
              'Stiffness K (Nm/rad)', 'Damping D (Nm s/rad)', 'Feedforward F (Nm)', 'Torque cmd (Nm)',
              'Goal current (mA)', 'Muscle control (1/0)']
DATA_COLUMNS = 10   # loaded trials: t, target, actual, velocity_raw, current, K, D, F, tau, goal_current
STAMP_FORMAT = '%d%m%Y_%H%M%S'   # ddmmyyyy_hhmmss


def stamped(name, when=None):
    """water_sine_amp30 -> water_sine_amp30_03122026_211530"""
    return f'{name}_{(when or datetime.now()).strftime(STAMP_FORMAT)}'


def unique_path(path):
    """name -> name, then name_1, name_2, ... if it already exists"""
    candidate, n = path, 1
    while os.path.exists(candidate):
        candidate = f'{path}_{n}'
        n += 1
    return candidate


def check_name(name):
    name = name.strip()
    if not name:
        raise ValueError('file name is empty')
    if any(c in name for c in '/\\:*?"<>|') or name in ('.', '..'):
        raise ValueError('file name must not contain / \\ : * ? " < > |')
    return name


class Recorder:
    """Writes samples (controller.Sample) to <folder>/<name>_<stamp>/<name>_<stamp>.csv. Thread-safe:
    write() is called from the controller's thread, start()/stop() from the GUI."""

    def __init__(self):
        self._lock = threading.Lock()
        self._file = None
        self._csv = None
        self.path = None           # the recording folder
        self.csv_path = None
        self.count = 0
        self.auto = False          # started by "record each run" -> stopped when the run ends
        self.started_at = 0.0

    @property
    def active(self):
        return self._file is not None

    def start(self, folder, name, auto=False):
        name = check_name(name)
        if self.active:
            raise RuntimeError('already recording')
        folder = os.path.expanduser(folder.strip() or '.')
        path = unique_path(os.path.join(folder, stamped(name)))   # time the recording starts
        os.makedirs(long_path(path))
        csv_path = os.path.join(path, os.path.basename(path) + '.csv')
        file = open(long_path(csv_path), 'w', newline='', encoding='utf-8')
        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)
        with self._lock:
            self._file, self._csv = file, writer
            self.path, self.csv_path = path, csv_path
            self.count, self.auto, self.started_at = 0, auto, time.monotonic()
        return path

    def write(self, s):
        with self._lock:
            if self._csv is None:
                return
            self._csv.writerow([f'{v:.4f}' for v in (
                s.t, s.target_angle_deg, s.actual_angle_deg, s.velocity_raw,
                s.current_ma, s.frequency_hz, s.phi)] +
                [f'{v:.6g}' for v in (s.stiffness_k, s.damping_d, s.feedforward_f,
                                      s.torque_cmd_nm, s.goal_current_ma)] +
                ['1' if s.control == 'muscle' else '0'])
            self.count += 1

    def stop(self):
        """Closes the file. Returns (recording folder, samples written)."""
        with self._lock:
            file, path, count = self._file, self.path, self.count
            self._file = self._csv = None
            self.auto = False
        if file is not None:
            file.close()
        return path, count


# ================================================================ loading
def read_csv(path):
    """Reads the GUI's CSVs and the old controller scripts' CSVs (first 5 columns are the same;
    CSVs with impedance have K, D, F, tau, goal current in columns 8-12).
    Returns an (n, DATA_COLUMNS) array; impedance columns are NaN where they were not recorded."""
    rows = []
    with open(long_path(path), encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 5:
                continue
            try:
                values = [float(x) for x in parts[:12]]
            except ValueError:
                continue   # header / comment line
            impedance = values[7:12] if len(values) >= 12 else [np.nan] * 5
            rows.append(values[:5] + impedance)
    return np.array(rows, dtype=float).reshape(-1, DATA_COLUMNS)


def is_recording(path):
    if os.path.isdir(long_path(path)):
        return bool(files_ending(path, '.csv')) or os.path.exists(long_path(os.path.join(path, 'metadata.yaml')))
    return path.lower().endswith('.csv')


def load_trials(path):
    """Returns [(name, data)] for a recording folder or a CSV file. A recording that holds
    several runs (time restarts at 0) is split into one trial per run."""
    path = os.path.normpath(path)
    if path.endswith('.db3'):
        path = os.path.dirname(path)
    if os.path.isdir(long_path(path)):
        name = os.path.basename(path)
        csvs = files_ending(path, '.csv')
        if csvs:
            data = read_csv(csvs[0])
        elif os.path.exists(long_path(os.path.join(path, 'metadata.yaml'))):
            raise ValueError('ROS 2 bag without a CSV copy: open it on a ROS 2 computer and export a CSV')
        else:
            raise ValueError(f'{path} is not a recording')
    else:
        name = os.path.splitext(os.path.basename(path))[0]
        data = read_csv(path)
    if len(data) == 0:
        raise ValueError(f'{name}: no samples')
    restarts = np.where(np.diff(data[:, 0]) < 0)[0] + 1
    parts = np.split(data, restarts)
    if len(parts) == 1:
        return [(name, data)]
    return [(f'{name} · run {i + 1}', part) for i, part in enumerate(parts) if len(part)]
