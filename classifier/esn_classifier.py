"""ESN (echo state network + ridge-regression readout) classifier for OmniFish recordings.

Trains ESN_RR_Classification from the InteractiveSearchLocomotion environment classifier
(model_1_esn_rr/env_pred.py) on tail-beat cycles and writes a model the OmniFish GUI can load
(esn_model.npz, NumPy only) plus env_pred's own .pt.

Input: recording CSVs (a recording folder, a .csv, or a folder holding many recordings). They are cut
into cycles by esn.py - the SAME code the GUI uses to classify live - so training and live use match:
rising zero-crossing of (target - center), time-based phase, resampled to --points per cycle.
Each cycle (points x the chosen features) is one sample; its class comes from the recording name
(--classes leftup rightup: the part of the name between _ that matches).

Hyperparameters are found with CMA-ES (Optuna CmaEsSampler, as in train_models_esn_rr.ipynb) or with a
grid (--search grid). The search only ever sees training cycles: for every evaluation below it is run
again on that evaluation's training part, scoring each trial by k-fold CV inside it (nested CV).

input_scale: env_pred draws the input weights W_in uniformly in +-0.1. With --tune-input-scale (default)
that range is a searched hyperparameter as well (W_in = uniform(-s, s), same random numbers otherwise).
--no-tune-input-scale keeps env_pred's 0.1.

Evaluation
  1. Stratified k-fold cross-validation: every cycle is tested once by a model that never saw it.
     The confusion matrix sums the out-of-fold predictions.
  2. Chronological hold-out: the first part of each recording trains, the last part tests.
  3. With --group-by REGEX (e.g. '_c(\\d+)_' = the center angle in the recording name): leave one group
     out - train on all other groups, test on the unseen one. The search inside every training part
     then also scores each trial by leaving one of its groups out, so the chosen settings are the ones
     that carry over to a group the model has not seen.
Finally the search runs on all cycles and that model is saved.

Needs (training only; the GUI needs none of these): torch, scikit-learn, optuna, matplotlib.
env_pred.py (the ESN model) is in this folder; --model-dir points at another copy if needed.

Example (from the OmniFish folder):
    python3 classifier/esn_classifier.py recordings --classes leftup rightup
"""
import argparse
import contextlib
import re
import glob
import importlib.util
import io
import itertools
import os
import sys
import time
import warnings
from datetime import datetime

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')   # env_pred's per-cycle loop: thread pools cost more than they save
import numpy as np  # noqa: E402

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_esn_module():
    """omnifish/esn.py (plain Python version) or the ROS 2 package's copy - the same file."""
    for relative in ('omnifish/esn.py', 'src/omnifish_control/omnifish_control/esn.py'):
        path = os.path.join(PROJECT_DIR, relative)
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location('omnifish_esn', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    sys.exit('esn.py not found next to this script')


esn = _load_esn_module()
# env_pred.py is a copy of InteractiveSearchLocomotion model_1_esn_rr/env_pred.py, kept next to this script.
DEFAULT_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
# Current only: the leftup / rightup difference is a steady current offset at fixed points of the cycle.
# The angle differs between recordings in a way that does not generalise (alone: below chance on the
# chronological split) and made the ESN unstable. Change with --features.
DEFAULT_FEATURES = ['current_ma']
DEFAULT_OUT = os.path.join(PROJECT_DIR, 'classifier', 'results')
ENV_PRED_INPUT_SCALE = 0.1      # env_pred: W_in = uniform(-0.1, 0.1)


# ---------------------------------------------------------------- data
def class_of(trial, classes):
    """The class whose name appears in the trial name (as an _-separated part)."""
    parts = trial.lower().split('_')
    found = [c for c in classes if c.lower() in parts]
    if len(found) != 1:
        raise ValueError(f'{trial}: expected exactly one of {classes} in the name, found {found or "none"}')
    return found[0]


def _is_recording_csv(name):
    lower = name.lower()
    return lower.endswith('.csv') and not lower.endswith('_predictions.csv')


def find_recordings(patterns):
    """Recording CSVs in the given folders / files / glob patterns. A recording folder holds
    <name>.csv; a folder of recordings is searched one level down."""
    found = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            if os.path.isfile(path):
                if _is_recording_csv(path):
                    found.append(path)
                continue
            if not os.path.isdir(path):
                raise FileNotFoundError(path)
            own = os.path.join(path, os.path.basename(os.path.normpath(path)) + '.csv')
            if os.path.exists(own):              # a recording folder
                found.append(own)
                continue
            # a folder of recordings: loose CSVs and recording folders
            found += [os.path.join(path, n) for n in sorted(os.listdir(path)) if _is_recording_csv(n)]
            for sub in sorted(os.listdir(path)):
                sub_path = os.path.join(path, sub)
                own = os.path.join(sub_path, sub + '.csv')
                if os.path.isdir(sub_path) and os.path.exists(own):
                    found.append(own)
    return sorted(set(found))


def read_rows(path):
    """Recording CSV -> rows (t, target, actual, velocity_raw, current, K, D, F, tau, goal current);
    impedance columns are NaN when the CSV has none. Split into runs where the time restarts."""
    rows = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 5:
                continue
            try:
                values = [float(x) for x in parts[:12]]
            except ValueError:
                continue    # header
            rows.append(values[:5] + (values[7:12] if len(values) >= 12 else [np.nan] * 5))
    rows = np.array(rows, dtype=float).reshape(-1, 10)
    restarts = np.flatnonzero(np.diff(rows[:, 0]) < 0) + 1
    return [part for part in np.split(rows, restarts) if len(part)]


def load(paths, classes, features, points):
    """Returns X (n_cycles, points, features), y (class index), cycle number, trial name, class names,
    and a per-recording summary."""
    xs, ys, numbers, trials, summary = [], [], [], [], []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        label = class_of(name, classes) if classes else name.split('_', 1)[0]
        runs = read_rows(path)
        for r, rows in enumerate(runs, start=1):
            trial = name if len(runs) == 1 else f'{name} run {r}'
            cycles = esn.cut(rows)
            for c in cycles:
                table = c.table(features, points)
                if not np.isfinite(table).all():
                    raise ValueError(f'{trial}: has no {features} data (impedance columns missing?)')
                xs.append(table)
                ys.append(label)
                numbers.append(c.number)
                trials.append(trial)
            summary.append(dict(recording=trial, label=label, cycles=len(cycles)))
    if not xs:
        raise ValueError('no cycles found')
    names = classes or sorted(set(ys))
    y = np.array([names.index(n) for n in ys])
    return np.array(xs), y, np.array(numbers), np.array(trials), names, summary


def _natural(text):
    """Sort key: '67' < '102'."""
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', text)]


def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for label in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == label))
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return [np.array(sorted(f)) for f in folds]


def chronological_split(y, numbers, trials, test_fraction):
    """Last test_fraction of every recording -> test."""
    train, test = [], []
    for trial in np.unique(trials):
        idx = np.flatnonzero(trials == trial)
        idx = idx[np.argsort(numbers[idx])]
        n_test = max(1, int(round(len(idx) * test_fraction)))
        train += list(idx[:-n_test])
        test += list(idx[-n_test:])
    return np.array(train), np.array(test)


# ---------------------------------------------------------------- the model (env_pred)
def scaled_esn_class(ESN):
    """env_pred's ESN_RR_Classification with the input-weight range as a parameter."""
    class ScaledESN(ESN):
        def __init__(self, input_scale=ENV_PRED_INPUT_SCALE, **kwargs):
            super().__init__(**kwargs)
            self.input_scale = input_scale

        def _initialize_matrices(self, n_inputs):
            super()._initialize_matrices(n_inputs)          # same random numbers as env_pred
            self.W_in = self.W_in * (self.input_scale / ENV_PRED_INPUT_SCALE)
    return ScaledESN


def make_model(ESN, params, seed):
    return ESN(n_reservoir=params['reservoir'], leak_rate=params['leak'],
               spectral_radius=params['radius'], lambda_reg=params['ridge'],
               input_scale=params['input_scale'], ignore_time_column=False,
               output_steps=params['pooling'], random_state=seed)


def fit_predict(ESN, params, seed, X, y, train, test):
    import torch
    torch.set_num_threads(1)            # env_pred runs one small matrix-vector product per step
    model = make_model(ESN, params, seed)
    with contextlib.redirect_stdout(io.StringIO()):   # fit() prints progress lines
        model.fit([X[i] for i in train], y[train])
    pred, conf = zip(*(model.predict(X[i]) for i in test))
    return np.array(pred), np.array(conf)


def describe(params):
    return (f"reservoir {params['reservoir']}, leak {params['leak']:.3g}, spectral radius "
            f"{params['radius']:.3g}, ridge {params['ridge']:.3g}, input scale {params['input_scale']:.3g}, "
            f"{params['pooling']} pooling")


# ---------------------------------------------------------------- fast search
class ReservoirBank:
    """Reservoir states of many cycles at once, for the hyperparameter search.

    Same random matrices (np.random.seed(seed), W_in then W_res, scaled to the spectral radius by
    the largest |eigenvalue|) and the same update and pooling as env_pred, but all cycles are run
    together (matrix-matrix products), and the raw matrices are cached per reservoir size."""

    def __init__(self, n_inputs, seed, threads):
        import torch
        self.torch = torch
        self.n_inputs, self.seed, self.threads = n_inputs, seed, threads
        self._cache = {}

    def _matrices(self, n_res):
        torch = self.torch
        if n_res not in self._cache:
            np.random.seed(self.seed)
            w_in = np.random.uniform(-0.1, 0.1, (n_res, self.n_inputs)) / ENV_PRED_INPUT_SCALE
            w_raw = np.random.uniform(-1.0, 1.0, (n_res, n_res))
            rho = torch.linalg.eigvals(torch.from_numpy(w_raw)).abs().max().item()
            self._cache[n_res] = (torch.tensor(w_in, dtype=torch.float32),
                                  torch.tensor(w_raw / rho, dtype=torch.float32))
        return self._cache[n_res]

    def states(self, x_scaled, params):
        """x_scaled: (n_cycles, steps, features) float32 tensor -> (n_cycles, n_res) pooled states."""
        torch = self.torch
        torch.set_num_threads(self.threads)
        w_in, w_res = self._matrices(params['reservoir'])
        w_in_t = (w_in * params['input_scale']).T.contiguous()
        w_res_t = (w_res * params['radius']).T.contiguous()
        leak = params['leak']
        x = torch.zeros(x_scaled.shape[0], params['reservoir'])
        total = torch.zeros_like(x)
        for t in range(x_scaled.shape[1]):
            x = (1.0 - leak) * x + leak * torch.tanh(x_scaled[:, t, :] @ w_in_t + x @ w_res_t)
            total += x
        return total / x_scaled.shape[1] if params['pooling'] == 'mean' else x


def ridge_scores(states, y, fit_on, score_on, ridge, n_classes):
    """env_pred's readout: W_out = solve(S'S + ridge I, S'Y).T, scores = S W_out'."""
    torch = __import__('torch')
    s = states[fit_on]
    onehot = torch.zeros(len(fit_on), n_classes)
    onehot[torch.arange(len(fit_on)), torch.as_tensor(y[fit_on])] = 1.0
    a = s.T @ s + ridge * torch.eye(s.shape[1])
    w_out = torch.linalg.solve(a, s.T @ onehot).T
    return (states[score_on] @ w_out.T).numpy()


class Searcher:
    """Chooses hyperparameters using only the given training cycles (k-fold CV inside them)."""

    def __init__(self, args, X, y, n_classes, groups=None):
        self.args, self.X, self.y, self.n_classes, self.groups = args, X, y, n_classes, groups
        self.bank = ReservoirBank(X.shape[2], args.seed, args.threads)

    def _scaled(self, train):
        """Cycles standardised with the training cycles' mean / std (as env_pred's StandardScaler)."""
        torch = self.bank.torch
        flat = self.X[train].reshape(-1, self.X.shape[2])
        mean, std = flat.mean(axis=0), flat.std(axis=0)
        std[std == 0] = 1.0
        return torch.tensor((self.X[train] - mean) / std, dtype=torch.float32)

    def cv_score(self, params, x_scaled, train, inner):
        """(accuracy, mean margin) of params by k-fold CV over the training cycles."""
        states = self.bank.states(x_scaled, params)
        position = {c: i for i, c in enumerate(train)}
        correct, margins = 0, []
        for test in inner:
            fit_on = [position[c] for c in train if c not in set(test)]
            score_on = [position[c] for c in test]
            scores = ridge_scores(states, self.y[train], np.array(fit_on), np.array(score_on),
                                  params['ridge'], self.n_classes)
            truth = self.y[test]
            correct += int(np.sum(scores.argmax(axis=1) == truth))
            own = scores[np.arange(len(test)), truth]
            scores[np.arange(len(test)), truth] = -np.inf
            margins += list(own - scores.max(axis=1))
        return correct / len(train), float(np.mean(margins))

    def select(self, train, label):
        args = self.args
        x_scaled = self._scaled(train)
        if self.groups is not None and len(np.unique(self.groups[train])) > 1:
            inner = [train[self.groups[train] == g] for g in np.unique(self.groups[train])]
        else:
            inner = [train[f] for f in stratified_folds(self.y[train], args.inner_folds, args.seed)]
        started = time.monotonic()
        if args.search == 'grid':
            best = max(self._grid(), key=lambda p: self.cv_score(p, x_scaled, train, inner))
            accuracy = self.cv_score(best, x_scaled, train, inner)[0]
        else:
            best, accuracy = self._cma(x_scaled, train, inner)
        print(f'  [{label}] {describe(best)} | inner CV {accuracy * 100:.1f} % '
              f'({time.monotonic() - started:.0f} s)', flush=True)
        return best, accuracy

    def _grid(self):
        a = self.args
        values = [a.reservoir, a.leak, a.radius, a.ridge, a.input_scale, a.pooling]
        keys = ['reservoir', 'leak', 'radius', 'ridge', 'input_scale', 'pooling']
        return [dict(zip(keys, v)) for v in itertools.product(*values)]

    def _cma(self, x_scaled, train, inner):
        import optuna
        from optuna.samplers import CmaEsSampler
        a = self.args
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        accuracies = {}

        def objective(trial):
            params = dict(
                reservoir=trial.suggest_int('reservoir', a.cma_reservoir[0], a.cma_reservoir[1], step=100),
                leak=trial.suggest_float('leak', 0.1, 0.9),
                radius=trial.suggest_float('radius', 0.7, 1.25),
                ridge=trial.suggest_float('ridge', 1e-4, 1.0, log=True),
                input_scale=(trial.suggest_float('input_scale', a.cma_input_scale[0], a.cma_input_scale[1],
                                                 log=True) if a.tune_input_scale else ENV_PRED_INPUT_SCALE),
                pooling=a.cma_pooling)
            try:
                accuracy, margin = self.cv_score(params, x_scaled, train, inner)
            except RuntimeError:          # singular matrix for extreme settings
                return 0.0
            accuracies[trial.number] = accuracy
            # accuracy first; the margin (<= 1 % weight) only separates trials with equal accuracy
            return accuracy + 0.01 * float(np.clip(margin, -1.0, 1.0))

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            study = optuna.create_study(direction='maximize', sampler=CmaEsSampler(seed=a.seed))
            study.optimize(objective, n_trials=a.trials)
        best = dict(study.best_params, pooling=a.cma_pooling)
        best.setdefault('input_scale', ENV_PRED_INPUT_SCALE)
        return best, accuracies[study.best_trial.number]


# ---------------------------------------------------------------- report
def confusion(y_true, y_pred, n):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def report(title, m, names):
    total = m.sum()
    lines = [f'{title}: accuracy {np.trace(m) / total * 100:.1f} % ({np.trace(m)}/{total})']
    width = max(len(n) for n in names) + 2
    lines.append(' ' * (width + 7) + ''.join(f'{n:>{width}}' for n in names) + '   recall')
    for i, name in enumerate(names):
        recall = m[i, i] / m[i].sum() * 100 if m[i].sum() else float('nan')
        lines.append(f'true {name:<{width}}  ' + ''.join(f'{v:>{width}}' for v in m[i]) + f'   {recall:5.1f} %')
    precision = [m[j, j] / m[:, j].sum() * 100 if m[:, j].sum() else float('nan') for j in range(len(names))]
    lines.append('precision' + ' ' * (width - 2) + ''.join(f'{p:>{width - 2}.1f} %' for p in precision))
    return '\n'.join(lines)


def plot(matrices, names, path, subtitle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.2 * len(matrices), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (title, m) in zip(axes, matrices):
        rows = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(rows, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f'{m[i, j]}\n{rows[i, j] * 100:.0f} %', ha='center', va='center',
                        color='white' if rows[i, j] > 0.6 else 'black', fontsize=12)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel('predicted')
        ax.set_ylabel('true')
        ax.set_title(f'{title}\naccuracy {np.trace(m) / m.sum() * 100:.1f} % ({np.trace(m)}/{m.sum()})')
    fig.suptitle(subtitle, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('recordings', nargs='+',
                   help='recording folders, recording CSVs, or folders of recordings (glob patterns allowed)')
    p.add_argument('--classes', nargs='+',
                   help='class names found in the recording names (default: the first part of the name)')
    p.add_argument('--features', nargs='+', default=DEFAULT_FEATURES, choices=sorted(esn.FEATURES),
                   metavar='FEATURE', help=f'inputs per cycle (default {DEFAULT_FEATURES}); '
                                           f'any of {", ".join(sorted(esn.FEATURES))}')
    p.add_argument('--points', type=int, default=100, help='points per cycle (time-based phase 0..100 %%)')
    p.add_argument('--model-dir', default=DEFAULT_MODEL_DIR, help='folder holding env_pred.py (default: this folder)')
    p.add_argument('--search', choices=['cma', 'grid'], default='cma')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--inner-folds', type=int, default=4, help='folds used to score each search trial')
    p.add_argument('--test-fraction', type=float, default=0.2, help='chronological hold-out')
    p.add_argument('--group-by', metavar='REGEX',
                   help="leave-one-group-out evaluation and search; the regex's first capture group, "
                        "found in the recording name, is the group (e.g. '_c(\\d+)_' = center angle)")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=min(8, os.cpu_count() or 1), help='torch threads in the search')
    p.add_argument('--out', default=DEFAULT_OUT, help='folder for the confusion-matrix plot, report, model')
    g = p.add_argument_group('CMA-ES (ranges as in train_models_esn_rr.ipynb: leak 0.1-0.9, spectral '
                             'radius 0.7-1.25, ridge 1e-4-1 log)')
    g.add_argument('--trials', type=int, default=150, help='CMA-ES trials per search (notebook: 150)')
    g.add_argument('--cma-reservoir', type=int, nargs=2, default=[100, 2000], metavar=('MIN', 'MAX'),
                   help='reservoir size range, steps of 100 (notebook: 500 5000)')
    g.add_argument('--tune-input-scale', action=argparse.BooleanOptionalAction, default=True)
    g.add_argument('--cma-input-scale', type=float, nargs=2, default=[0.01, 5.0], metavar=('MIN', 'MAX'))
    g.add_argument('--cma-pooling', choices=['mean', 'last'], default='last')
    g = p.add_argument_group('grid (--search grid): every combination of the listed values')
    g.add_argument('--reservoir', type=int, nargs='+', default=[500])
    g.add_argument('--leak', type=float, nargs='+', default=[0.1, 0.3, 0.5, 0.8, 1.0])
    g.add_argument('--radius', type=float, nargs='+', default=[0.9])
    g.add_argument('--ridge', type=float, nargs='+', default=[0.001, 0.1])
    g.add_argument('--input-scale', type=float, nargs='+', default=[ENV_PRED_INPUT_SCALE])
    g.add_argument('--pooling', nargs='+', choices=['mean', 'last'], default=['mean', 'last'])
    args = p.parse_args()

    sys.path.insert(0, os.path.abspath(args.model_dir))
    from env_pred import ESN_RR_Classification
    ESN = scaled_esn_class(ESN_RR_Classification)

    paths = find_recordings(args.recordings)
    if not paths:
        sys.exit('no recording CSVs found')
    X, y, numbers, trials, names, summary = load(paths, args.classes, args.features, args.points)
    if len(names) < 2:
        sys.exit(f'need at least 2 classes, got {names}')
    counts = ', '.join(f'{n}: {np.sum(y == i)}' for i, n in enumerate(names))
    if args.search == 'cma':
        search = (f'CMA-ES, {args.trials} trials, reservoir {args.cma_reservoir[0]}-{args.cma_reservoir[1]}, '
                  + (f'input scale {args.cma_input_scale[0]:g}-{args.cma_input_scale[1]:g}'
                     if args.tune_input_scale else 'input scale 0.1 (env_pred)')
                  + f', {args.cma_pooling} pooling; scored by {args.inner_folds}-fold CV inside each training part')
    else:
        search = f'grid search; scored by {args.inner_folds}-fold CV inside each training part'
    out = ['recordings: ' + ', '.join(f"{r['recording']} ({r['label']}, {r['cycles']} cycles)" for r in summary),
           f'cycles: {len(X)} ({counts}), input per cycle {X.shape[1]} x {X.shape[2]} '
           f'({", ".join(args.features)})', f'hyperparameters: {search}', '']
    print('\n'.join(out), flush=True)
    groups = None
    if args.group_by:
        found = [re.search(args.group_by, t) for t in trials]
        missing = sorted({t for t, f in zip(trials, found) if not f})
        if missing:
            sys.exit(f'--group-by {args.group_by!r} not found in: {", ".join(missing)}')
        groups = np.array([f.group(1) if f.groups() else f.group(0) for f in found])
        if len(np.unique(groups)) < 2:
            sys.exit(f'--group-by {args.group_by!r} gives only one group')
        print(f'groups ({args.group_by}): {", ".join(sorted(set(groups), key=_natural))}', flush=True)
        search += f'; with --group-by, scored by leaving one group out instead'
        out[2] = f'hyperparameters: {search}'
    searcher = Searcher(args, X, y, len(names), groups)
    everything = np.arange(len(y))

    # 1. stratified k-fold cross-validation (out-of-fold predictions; settings chosen per fold)
    oof = np.empty(len(y), dtype=int)
    for k, test in enumerate(stratified_folds(y, args.folds, args.seed), start=1):
        train = np.setdiff1d(everything, test)
        params, inner = searcher.select(train, f'fold {k}/{args.folds}')
        oof[test], _ = fit_predict(ESN, params, args.seed, X, y, train, test)
        out.append(f'  fold {k}: {describe(params)} (inner CV {inner * 100:.1f} %) -> '
                   f'{np.sum(oof[test] == y[test])}/{len(test)} correct')
    m_cv = confusion(y, oof, len(names))
    out += [report(f'{args.folds}-fold cross-validation', m_cv, names), '']

    # 2. chronological hold-out
    train, test = chronological_split(y, numbers, trials, args.test_fraction)
    params, inner = searcher.select(train, 'chronological')
    pred, _ = fit_predict(ESN, params, args.seed, X, y, train, test)
    m_time = confusion(y[test], pred, len(names))
    out += [f'  chosen on the training part: {describe(params)} (inner CV {inner * 100:.1f} %)',
            report(f'chronological hold-out (train first {100 - args.test_fraction * 100:.0f} % '
                   f'of each recording, test last {args.test_fraction * 100:.0f} %)', m_time, names), '']

    # 3. leave one group out
    m_group = None
    if groups is not None:
        pred = np.empty(len(y), dtype=int)
        per_group = []
        for g in sorted(set(groups), key=_natural):
            test = np.flatnonzero(groups == g)
            train = np.flatnonzero(groups != g)
            params, inner = searcher.select(train, f'without {g}')
            pred[test], _ = fit_predict(ESN, params, args.seed, X, y, train, test)
            ok = np.sum(pred[test] == y[test])
            per_group.append(f'  {g}: {ok}/{len(test)} correct ({ok / len(test) * 100:.0f} %), '
                             f'trained on the other groups with {describe(params)} (inner {inner * 100:.1f} %)')
        m_group = confusion(y, pred, len(names))
        out += per_group + [report(f'leave one group out ({args.group_by}; every group tested by a model '
                                   f'that never saw it)', m_group, names), '']

    # 4. final model: search on all cycles, train on all cycles
    os.makedirs(args.out, exist_ok=True)
    params, inner = searcher.select(everything, 'final')
    model = make_model(ESN, params, args.seed)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(list(X), y)
        model.save_model(os.path.join(args.out, 'esn_model.pt'))
    train_acc = np.mean([model.predict(x)[0] == t for x, t in zip(X, y)]) * 100
    accuracy = lambda m: round(float(np.trace(m) / m.sum() * 100), 1)  # noqa: E731
    portable = esn.EsnModel(
        model.W_in, model.W_res, model.W_out, model.scaler.mean_, model.scaler.scale_, params['leak'],
        params['pooling'], names, args.features, args.points,
        info=dict(created=datetime.now().isoformat(timespec='seconds'), recordings=summary,
                  hyperparameters={k: (v if isinstance(v, str) else float(v)) for k, v in params.items()},
                  search=search, cv_accuracy_pct=accuracy(m_cv), chronological_accuracy_pct=accuracy(m_time),
                  **({'group_by': args.group_by, 'leave_one_group_out_accuracy_pct': accuracy(m_group)}
                     if m_group is not None else {}),
                  inner_cv_pct=round(inner * 100, 1)))
    npz_path = os.path.join(args.out, 'esn_model.npz')
    portable.save(npz_path)
    same = np.mean([int(np.argmax(portable.probabilities(x))) == model.predict(x)[0] for x in X]) * 100
    out.append(f'final model ({describe(params)}; inner CV {inner * 100:.1f} %, accuracy on its own '
               f'training cycles {train_acc:.1f} %), trained on all {len(X)} cycles\n'
               f'  -> {npz_path}   (load this in the GUI; same prediction as env_pred for {same:.0f} % of cycles)\n'
               f'  -> {os.path.join(args.out, "esn_model.pt")}   (env_pred ESN_RR_Classification.load_model)\n'
               f'  classes in order: {names}; input columns: {args.features}')

    matrices = [(f'{args.folds}-fold cross-validation', m_cv), ('chronological hold-out', m_time)]
    if m_group is not None:
        matrices.append(('leave one group out (unseen group)', m_group))
    plot(matrices, names, os.path.join(args.out, 'confusion_matrix.png'),
         f'ESN-RR, {search}\nfeatures: {", ".join(args.features)}')
    out.append(f'confusion matrix plot -> {os.path.join(args.out, "confusion_matrix.png")}')
    text = '\n'.join(out)
    with open(os.path.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print('\n' + '\n'.join(out[4:]))


if __name__ == '__main__':
    main()
