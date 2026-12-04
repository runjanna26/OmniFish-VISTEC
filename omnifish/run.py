"""Run the tail once from the command line, without the GUI, and record it.

    python -m omnifish.run                                   # settings from config/tail.yaml
    python -m omnifish.run --port COM8 --set frequency_hz=0.5 --set run_mode=cycles --set n_cycles=30
    python -m omnifish.run --label water --set control=muscle --set muscle_a=0.2
    python -m omnifish.run --no-record                       # just move the tail

Writes recordings/<name>_ddmmyyyy_hhmmss/ with the CSV and the cycles JSON (like the GUI).
Ctrl+C ends the run early; the tail returns to the center and the recording is kept.
"""
import argparse
import os
import signal
import sys

from .config import DEFAULT_RECORDING_DIR, MOTOR_DEFAULTS, apply_overrides, load_config
from .controller import TailController
from .cycles import cycles_json_path, export_cycles
from .recording import Recorder, load_trials


def auto_name(cfg, label):
    """Same scheme as the GUI's Auto name."""
    freq = cfg['frequency_hz'] if cfg['mode'] == 'sine' else \
        round(cfg['cpg_phi'] * cfg['cpg_rate_hz'] / (2 * 3.141592653589793), 2)
    name = f"{label}_{cfg['mode']}_amp{cfg['amplitude_deg']:g}_c{cfg['center_angle']:g}_f{freq:g}"
    if cfg['run_mode'] == 'cycles':
        name += f"_n{cfg['n_cycles']:g}"
    if cfg['control'] == 'muscle':
        name += f"_mus_a{cfg['muscle_a']:g}_b{cfg['muscle_b']:g}"
        if cfg['muscle_beta']:
            name += f"_beta{cfg['muscle_beta']:g}"
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the OmniFish tail once and record it.')
    parser.add_argument('--config', help='settings file (default: config/tail.yaml)')
    parser.add_argument('--port', help="serial port, e.g. COM8 or /dev/ttyUSB0 (default: the config's device)")
    parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                        help='override a setting, e.g. --set amplitude_deg=20 (repeatable)')
    parser.add_argument('--label', default='air', help='name prefix / dataset label (default: air)')
    parser.add_argument('--name', help='recording name (default: built from the settings like the GUI)')
    parser.add_argument('--folder', default=DEFAULT_RECORDING_DIR, help='where recordings go')
    parser.add_argument('--points', type=int, default=100, help='points per exported cycle (0 = raw)')
    parser.add_argument('--no-record', action='store_true', help='do not record')
    parser.add_argument('--no-cycles', action='store_true', help='do not write the cycles JSON')
    args = parser.parse_args(argv)

    try:
        cfg = apply_overrides(load_config(args.config), args.set)
    except Exception as error:
        sys.exit(f'settings: {error}')

    recorder = Recorder()
    controller = TailController(on_sample=recorder.write)
    try:
        controller.connect(args.port or cfg['device'], {k: cfg[k] for k in MOTOR_DEFAULTS}, cfg['center_angle'])
    except Exception as error:
        sys.exit(f'could not connect: {error}')

    path = None
    try:
        if not args.no_record:
            path = recorder.start(args.folder, args.name or auto_name(cfg, args.label))
            print(f'recording to {path}')
        try:
            controller.start(cfg)
        except Exception as error:
            sys.exit(f'could not start: {error}')
        # Ctrl+C: end the run (the tail goes back to the center), keep what was recorded
        signal.signal(signal.SIGINT, lambda *_: controller.stop())
        while controller.running:
            controller.wait(0.2)          # short waits so Ctrl+C is handled promptly (Windows too)
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        controller.close()
        path, count = recorder.stop()

    if path:
        print(f'saved {count} samples to {path}')
        if count and not args.no_cycles:
            try:
                for trial, data in load_trials(path):
                    json_path = cycles_json_path(path, trial)
                    n = export_cycles(trial, data, json_path, args.points, source=path)
                    print(f'{n} cycles -> {os.path.basename(json_path)}')
            except Exception as error:
                sys.exit(f'cycle export FAILED: {error}')


if __name__ == '__main__':
    main()
