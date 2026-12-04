"""Settings of the OmniFish tail: defaults, loading config/tail.yaml, and checking a run's settings."""
import os

import yaml

from .waveforms import SO2CPG, SineWave

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PROJECT_DIR, 'config', 'tail.yaml')
DEFAULT_RECORDING_DIR = os.path.join(PROJECT_DIR, 'recordings')

MODES = ('sine', 'cpg')
RUN_MODES = ('duration', 'cycles')
CONTROLS = ('position', 'muscle')

MOTOR_DEFAULTS = dict(
    device='auto',                  # auto = first FTDI adapter (U2D2); or COM8, /dev/ttyUSB0, ...
    baudrate=1_000_000,
    dxl_id=1,
    position_p_gain=800,
    position_d_gain=3000,
    min_angle=0.0,
    max_angle=180.0,
)
MOTION_DEFAULTS = dict(
    mode='sine',
    center_angle=87.0,
    amplitude_deg=30.0,
    frequency_hz=0.1,
    cpg_alpha=1.1,
    cpg_phi=0.1,
    cpg_rate_hz=50.0,
    control_rate_hz=100.0,
    run_mode='duration',
    duration_s=15.0,
    n_cycles=20,
    # ---- impedance / muscle model ----
    control='position',
    muscle_a=1.0,                   # base compliance (smaller = stiffer)
    muscle_b=20.0,                  # sensitivity to the tracking error
    muscle_beta=0.0,                # weight of the velocity error
    torque_constant_nm_per_a=1.78,  # motor torque per amp; ~XM430-W350 at 12 V - set for your motor
    max_current_ma=1000.0,          # limit on the goal current sent in muscle control
    safety_margin_deg=30.0,         # abort if |actual - center| > amplitude + this (GUI degrees)
)
DEFAULTS = {**MOTOR_DEFAULTS, **MOTION_DEFAULTS}


def _typed(name, value):
    """Convert to the default's type, so 87 and 87.0 (or '87' from the command line) both work."""
    default = DEFAULTS[name]
    try:
        if isinstance(default, bool):
            return value if isinstance(value, bool) else str(value).lower() in ('1', 'true', 'yes')
        if isinstance(default, int):
            return int(float(value))
        if isinstance(default, float):
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name}: {value!r} is not a valid {type(default).__name__}') from None


def load_config(path=None):
    """DEFAULTS overridden by the YAML file (path, or config/tail.yaml if it exists)."""
    config = dict(DEFAULTS)
    path = path or DEFAULT_CONFIG
    if not os.path.exists(path):
        if path != DEFAULT_CONFIG:
            raise FileNotFoundError(f'config file not found: {path}')
        return config
    with open(path, encoding='utf-8') as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f'{path}: expected "name: value" lines')
    unknown = sorted(set(loaded) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'{path}: unknown setting(s) {", ".join(unknown)}')
    for name, value in loaded.items():
        config[name] = _typed(name, value)
    return config


def apply_overrides(config, overrides):
    """overrides: dict, or 'name=value' strings (command line). Returns a new dict."""
    config = dict(config)
    if not isinstance(overrides, dict):
        pairs = {}
        for item in overrides:
            if '=' not in item:
                raise ValueError(f'expected name=value, got {item!r}')
            name, value = item.split('=', 1)
            pairs[name.strip()] = value.strip()
        overrides = pairs
    for name, value in overrides.items():
        if name not in DEFAULTS:
            raise ValueError(f'unknown setting {name!r}')
        config[name] = _typed(name, value)
    return config


def make_waveform(cfg):
    """Checks a run's settings and returns its waveform. Raises ValueError with a readable reason."""
    if cfg['mode'] not in MODES:
        raise ValueError(f"mode must be 'sine' or 'cpg' (got '{cfg['mode']}')")
    if cfg['run_mode'] not in RUN_MODES:
        raise ValueError(f"run_mode must be 'duration' or 'cycles' (got '{cfg['run_mode']}')")
    if cfg['control'] not in CONTROLS:
        raise ValueError(f"control must be 'position' or 'muscle' (got '{cfg['control']}')")
    if cfg['control_rate_hz'] <= 0:
        raise ValueError('control_rate_hz must be > 0')
    if cfg['run_mode'] == 'duration' and cfg['duration_s'] <= 0:
        raise ValueError('duration_s must be > 0')
    if cfg['run_mode'] == 'cycles' and cfg['n_cycles'] < 1:
        raise ValueError('n_cycles must be >= 1')
    if cfg['run_mode'] == 'cycles' and cfg['amplitude_deg'] <= 0:
        raise ValueError('cycles mode needs amplitude_deg > 0 (no zero-crossings otherwise)')
    if cfg['control'] == 'muscle':
        if cfg['muscle_a'] <= 0:
            raise ValueError('muscle_a must be > 0')
        if cfg['muscle_b'] < 0 or cfg['muscle_beta'] < 0:
            raise ValueError('muscle_b and muscle_beta must be >= 0')
        if cfg['torque_constant_nm_per_a'] <= 0 or cfg['max_current_ma'] <= 0:
            raise ValueError('torque_constant_nm_per_a and max_current_ma must be > 0')
    if cfg['mode'] == 'sine':
        return SineWave(cfg['frequency_hz'])
    return SO2CPG(cfg['cpg_alpha'], cfg['cpg_phi'], cfg['cpg_rate_hz'])
