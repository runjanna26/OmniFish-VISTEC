"""ESN cycle classifier for the GUI: load a trained model, cut live samples into tail-beat cycles,
classify every finished cycle in a background thread. NumPy only (no torch, no ROS), so the same
file serves the plain-Python (Windows) and the ROS 2 GUI.

Model file (.npz, written by classifier/esn_classifier.py): an echo state network as in
ESN_RR_Classification (InteractiveSearchLocomotion model_1_esn_rr/env_pred.py):
    u = (cycle - mean) / scale                                     (StandardScaler)
    x(t) = (1 - leak) x(t-1) + leak tanh(W_in u(t) + W_res x(t-1)),  x(0) = 0
    pooled = x(last) or mean of x(t);  probabilities = softmax(W_out pooled)

Cycle cut (identical for training and live use): a cycle starts at every rising zero-crossing of
(target angle - center), values within 1 % of the amplitude count as 0 (OnlineGaitSegmenter's rule),
and runs to the next crossing. The crossing time is interpolated between the two samples around it;
the cycle is resampled at evenly spaced phases 0..100 % of that time span (time-based phase).
"""
import json
import queue
import threading
import time

import numpy as np

FORMAT = 'omnifish-esn-v1'
ZERO_SNAP = 0.01            # same as waveforms.ZERO_SNAP
MIN_SAMPLES = 5             # same as cycles.MIN_SAMPLES
VELOCITY_RPM_PER_UNIT = 0.229

# Row layout used here: t, target, actual, velocity_raw, current, K, D, F, tau, goal_current
# (the same columns as the recording CSV without frequency / phi / control flag)
ROW_FIELDS = ('t', 'target_angle_deg', 'actual_angle_deg', 'velocity_raw', 'current_ma',
              'stiffness_k', 'damping_d', 'feedforward_f', 'torque_cmd_nm', 'goal_current_ma')
FEATURES = {                # feature name (as in the cycle JSON) -> (row column, factor)
    't_s': (0, 1.0), 'target_angle_deg': (1, 1.0), 'actual_angle_deg': (2, 1.0),
    'velocity_rpm': (3, VELOCITY_RPM_PER_UNIT), 'current_ma': (4, 1.0),
    'stiffness_k': (5, 1.0), 'damping_d': (6, 1.0), 'feedforward_f': (7, 1.0),
    'torque_cmd_nm': (8, 1.0), 'goal_current_ma': (9, 1.0),
}


def sample_row(sample):
    """Controller sample (Windows Sample or ROS TailSample) -> row tuple."""
    return tuple(float(getattr(sample, name)) for name in ROW_FIELDS)


# ---------------------------------------------------------------- model
class EsnModel:
    def __init__(self, w_in, w_res, w_out, mean, scale, leak, pooling, classes, features, points, info=None):
        self.w_in, self.w_res, self.w_out = (np.asarray(w, dtype=float) for w in (w_in, w_res, w_out))
        self.mean, self.scale = np.asarray(mean, dtype=float), np.asarray(scale, dtype=float)
        self.leak, self.pooling = float(leak), str(pooling)
        self.classes, self.features = [str(c) for c in classes], [str(f) for f in features]
        self.points = int(points)
        self.info = info or {}
        unknown = [f for f in self.features if f not in FEATURES]
        if unknown:
            raise ValueError(f'model uses unknown input(s) {unknown}')
        n_res = self.w_res.shape[0]
        if (self.w_in.shape != (n_res, len(self.features)) or self.w_out.shape != (len(self.classes), n_res)
                or self.pooling not in ('last', 'mean')):
            raise ValueError('model file is inconsistent')

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if 'format' not in f or str(f['format']) != FORMAT:
                raise ValueError(f'{path} is not an OmniFish ESN model ({FORMAT}); '
                                 'make one with classifier/esn_classifier.py')
            return cls(f['w_in'], f['w_res'], f['w_out'], f['mean'], f['scale'], float(f['leak']),
                       str(f['pooling']), list(f['classes']), list(f['features']), int(f['points']),
                       json.loads(str(f['info'])))

    def save(self, path):
        f32 = np.float32        # as env_pred computes; halves the file
        np.savez_compressed(
            path, format=np.array(FORMAT), w_in=self.w_in.astype(f32), w_res=self.w_res.astype(f32),
            w_out=self.w_out.astype(f32),
            mean=self.mean, scale=self.scale, leak=np.array(self.leak), pooling=np.array(self.pooling),
            classes=np.array(self.classes), features=np.array(self.features), points=np.array(self.points),
            info=np.array(json.dumps(self.info)))

    @property
    def n_reservoir(self):
        return self.w_res.shape[0]

    def probabilities(self, table):
        """table: (points, features) -> class probabilities."""
        u = (np.asarray(table, dtype=float) - self.mean) / self.scale
        x = np.zeros(self.n_reservoir)
        total = np.zeros(self.n_reservoir)
        for u_t in u:
            x = (1.0 - self.leak) * x + self.leak * np.tanh(self.w_in @ u_t + self.w_res @ x)
            total += x
        pooled = total / len(u) if self.pooling == 'mean' else x
        scores = self.w_out @ pooled
        scores = np.exp(scores - scores.max())
        return scores / scores.sum()

    def describe(self):
        return (f'{" / ".join(self.classes)} · input {", ".join(self.features)} · '
                f'{self.points} points · reservoir {self.n_reservoir}')


# ---------------------------------------------------------------- cycles
class Cycle:
    def __init__(self, window, start_s, end_s, number):
        self.window = window            # rows: one before the crossing sample .. the next crossing sample
        self.start_s, self.end_s, self.number = start_s, end_s, number

    @property
    def period_s(self):
        return self.end_s - self.start_s

    @property
    def samples(self):
        return len(self.window) - 2

    def table(self, features, points):
        """(points, features): each feature interpolated at evenly spaced phases 0..100 %."""
        phase = (self.window[:, 0] - self.start_s) / self.period_s * 100.0
        at = np.linspace(0.0, 100.0, points)
        return np.column_stack([np.interp(at, phase, self.window[:, FEATURES[f][0]]) * FEATURES[f][1]
                                for f in features])


class CycleCutter:
    """Feed rows one at a time; returns a Cycle whenever one is complete."""

    def __init__(self, center, amplitude, min_samples=MIN_SAMPLES):
        self.center = float(center)
        self.snap = ZERO_SNAP * abs(float(amplitude))
        self.min_samples = min_samples
        self.rows = []
        self.previous = 0.0             # OnlineGaitSegmenter: the previous value starts at 0
        self.start = None               # (index of the crossing sample in rows, crossing time)
        self.count = 0

    def add(self, row):
        reference = row[1] - self.center
        value = 0.0 if abs(reference) < self.snap else reference
        self.rows.append(row)
        crossing = self.previous < 0.0 <= value
        self.previous = value
        if not crossing:
            if self.start is None and len(self.rows) > 2:
                del self.rows[:-2]      # before the first crossing only the last row matters
            return None
        i = len(self.rows) - 1
        r0, r1 = self.rows[i - 1][1] - self.center, reference
        fraction = 1.0 if r1 <= r0 else min(max(-r0 / (r1 - r0), 0.0), 1.0)
        t0 = self.rows[i - 1][0]
        t_cross = t0 + fraction * (row[0] - t0)
        cycle = None
        if self.start is not None:
            first, t_start = self.start
            if i - first >= self.min_samples:
                self.count += 1
                cycle = Cycle(np.array(self.rows[first - 1:i + 1], dtype=float), t_start, t_cross, self.count)
        del self.rows[:i - 1]           # keep the row before the new crossing
        self.start = (1, t_cross)
        return cycle


def cut(rows, center=None, amplitude=None, min_samples=MIN_SAMPLES):
    """All complete cycles of a recorded run (rows as above). Center / amplitude default to the
    middle and half range of the target angle, as the recording's cycle export does."""
    rows = np.asarray(rows, dtype=float)
    if len(rows) < 3:
        return []
    target = rows[:, 1]
    center = 0.5 * (target.max() + target.min()) if center is None else center
    amplitude = 0.5 * (target.max() - target.min()) if amplitude is None else amplitude
    cutter = CycleCutter(center, amplitude, min_samples)
    return [c for c in (cutter.add(tuple(r)) for r in rows) if c is not None]


# ---------------------------------------------------------------- live
class LiveClassifier:
    """Classifies the cycles of the running tail in its own thread.

    feed(sample) is cheap (one queue.put) and may be called from the control / ROS thread.
    on_result(dict) is called from the classifier thread - pass it on to the GUI thread."""

    def __init__(self, on_result):
        self.on_result = on_result
        self.model = None
        self.enabled = False
        self._wave = (0.0, 0.0)
        self._queue = queue.Queue()
        threading.Thread(target=self._work, daemon=True, name='esn-classifier').start()

    @property
    def active(self):
        return self.enabled and self.model is not None

    def set_wave(self, center, amplitude):
        """The run's center angle and amplitude (where the zero-crossings are)."""
        self._wave = (float(center), float(amplitude))

    def begin(self):
        """A run starts: cycles are counted from here."""
        self._queue.put(('begin', self._wave))

    def end(self):
        self._queue.put(('end',))

    def feed(self, sample):
        if self.active:
            self._queue.put(('row', sample_row(sample)))

    def close(self):
        self._queue.put(None)

    def _work(self):
        cutter, last_t = None, None

        def new_cutter(wave):
            center, amplitude = wave
            return CycleCutter(center, amplitude) if amplitude > 0 else None

        while True:
            item = self._queue.get()
            if item is None:
                return
            if item[0] == 'begin':
                cutter, last_t = new_cutter(item[1]), None
                continue
            if item[0] == 'end':
                cutter = None
                continue
            row = item[1]
            if cutter is None or (last_t is not None and row[0] < last_t):
                # switched on during a run, or the time restarted: a new run whose 'begin' has not
                # arrived (yet) - over ROS the running flag and the samples are separate topics, so
                # their order is not guaranteed
                cutter = new_cutter(self._wave)
            last_t = row[0]
            model = self.model
            if cutter is None or model is None:
                continue
            try:
                cycle = cutter.add(row)
                if cycle is None:
                    continue
                started = time.perf_counter()
                p = model.probabilities(cycle.table(model.features, model.points))
                best = int(np.argmax(p))
                self.on_result(dict(
                    cycle=cycle.number, start_s=cycle.start_s, period_s=cycle.period_s,
                    samples=cycle.samples, label=model.classes[best], confidence=float(p[best]),
                    probabilities={c: float(v) for c, v in zip(model.classes, p)},
                    classes=list(model.classes), compute_ms=(time.perf_counter() - started) * 1000.0))
            except Exception as error:       # never let a bad cycle stop the thread
                self.on_result(dict(error=str(error)))
