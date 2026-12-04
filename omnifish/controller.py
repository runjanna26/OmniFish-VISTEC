"""The OmniFish tail controller (no ROS): runs the tail in a background thread.

A run commands a sine wave or an SO(2) CPG around center_angle. Every control-loop step produces a
Sample, handed to on_sample (the GUI's plots and the recorder). Run length (run_mode):
  duration  run for duration_s seconds
  cycles    run until n_cycles complete tail-beat cycles are recorded, whatever the frequency.
            Cycles are counted like the offline cycle cut (rising zero-crossings of the command),
            so the warm-up from the start to the first crossing is not counted.
Control (control):
  position  the Dynamixel's own PD loop follows the commanded angle (Goal Position)
  muscle    adaptive impedance control (MuscleModel, muscle_model.py): every step the PC computes
            stiffness K, damping D and feedforward F from the tracking error and sends the torque
            tau = -F - K*e - D*de as Goal Current (current = tau / torque_constant, limited to
            max_current_ma). The motor runs in current mode for the run and returns to position mode
            at the center afterwards. A run is aborted if the tail leaves
            center +- (amplitude + safety_margin_deg).

    controller = TailController(on_sample=print)
    controller.connect('COM8', motor_settings, center_angle=87)
    controller.start(settings)          # returns at once; the run ends by itself or with stop()
"""
import ctypes
import sys
import threading
import time
from dataclasses import dataclass

import serial

from .config import make_waveform
from .muscle_model import MuscleModel
from .tail_motor import TailMotor, latency_advice, resolve_device, usb_latency_timer
from .waveforms import CycleCounter

TAIL_SAMPLES = 5        # cycles mode: keep recording a few samples after the last crossing so the
                        # offline cut (estimated center) sees that crossing too
MAX_FAILED_READS = 20   # consecutive failed reads (motor not answering) before a run is aborted
SPIN_S = 0.0015         # the last part of each wait is a busy-wait, for an even sample spacing


@dataclass
class Sample:
    """One control-loop step (the same fields the ROS version recorded)."""
    t: float                    # s since the run started
    mode: str                   # sine | cpg
    control: str                # position | muscle
    target_angle_deg: float
    actual_angle_deg: float
    velocity_raw: int           # x 0.229 rpm
    current_ma: float
    frequency_hz: float
    phi: float
    stiffness_k: float = 0.0    # impedance (muscle model); 0 in position control
    damping_d: float = 0.0
    feedforward_f: float = 0.0
    torque_cmd_nm: float = 0.0
    goal_current_ma: float = 0.0


class _FineTimer:
    """Windows: ask for 1 ms timer resolution during a run (the default is 15.6 ms, which makes
    time.sleep far too coarse for a 100 Hz loop). Does nothing on other systems."""

    def __enter__(self):
        self._winmm = None
        if sys.platform.startswith('win'):
            try:
                self._winmm = ctypes.WinDLL('winmm')
                self._winmm.timeBeginPeriod(1)
            except OSError:
                self._winmm = None
        return self

    def __exit__(self, *_):
        if self._winmm is not None:
            self._winmm.timeEndPeriod(1)


def _sleep_until(deadline):
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > SPIN_S:
            time.sleep(remaining - SPIN_S)


def print_log(level, text):
    """Print a log line; never fails (no console under pythonw, or a console that lacks ≈ ° ±)."""
    stream = sys.stderr if level in ('warn', 'error') else sys.stdout
    if stream is None:
        return
    line = f'[{level}] {text}'
    try:
        print(line, file=stream, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(stream, 'encoding', None) or 'ascii'
        try:
            print(line.encode(encoding, 'replace').decode(encoding), file=stream, flush=True)
        except Exception:
            pass
    except Exception:
        pass


class TailController:
    def __init__(self, on_sample=None, on_running=None, on_log=None):
        """Callbacks run in the controller's thread: on_sample(Sample), on_running(bool),
        on_log(level, text) with level 'info' | 'warn' | 'error'."""
        self.on_sample = on_sample or (lambda sample: None)
        self.on_running = on_running or (lambda running: None)
        self.on_log = on_log or print_log
        self.motor = None
        self.device = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None

    # ---- connection
    @property
    def connected(self):
        return self.motor is not None and self.motor.is_open

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def connect(self, device, motor_cfg, center_angle):
        """Opens the port and puts the motor in position mode at center_angle.
        device: 'auto', 'COM8', '/dev/ttyUSB0', ... Returns a one-line description."""
        with self._lock:
            if self.running:
                raise RuntimeError('a run is in progress')
            self._disconnect()
            device = resolve_device(device)
            motor = TailMotor(device, motor_cfg['baudrate'], motor_cfg['dxl_id'],
                              motor_cfg['min_angle'], motor_cfg['max_angle'])
            motor.open(motor_cfg['position_p_gain'], motor_cfg['position_d_gain'], center_angle)
            self.motor, self.device = motor, device
        message = f'tail motor {motor.model_name} (ID {motor_cfg["dxl_id"]}) ready on {device}'
        self.on_log('info', message)
        latency_ms, where = usb_latency_timer(device)
        if latency_ms is not None and latency_ms > 1:
            self.on_log('warn', f'USB latency timer of {device} is {latency_ms} ms: the loop cannot run faster '
                                f'than ~{1000 / latency_ms:.0f} Hz. Fix: '
                                + latency_advice(device, latency_ms, where))
        return message

    def disconnect(self):
        self.stop(wait=True)
        with self._lock:
            self._disconnect()

    def _disconnect(self):
        if self.motor is not None:
            self.motor.close()
        self.motor = self.device = None

    # ---- runs
    def start(self, cfg):
        """Starts one run with these settings (see config.MOTION_DEFAULTS). Returns a message;
        raises ValueError (bad settings) or RuntimeError (not connected / already running)."""
        with self._lock:
            if not self.connected:
                raise RuntimeError('motor not connected')
            if self.running:
                raise RuntimeError('a run is already in progress')
            cfg = dict(cfg)
            waveform = make_waveform(cfg)
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, args=(cfg, waveform), daemon=True,
                                            name='tail-run')
            self._thread.start()
        if cfg['run_mode'] == 'cycles':
            length = (f"{cfg['n_cycles']} cycles + warm-up, "
                      f"≈{(cfg['n_cycles'] + 1) / waveform.frequency_hz:.1f} s")
        else:
            length = f"{cfg['duration_s']:g} s"
        control = (f", muscle a={cfg['muscle_a']:g} b={cfg['muscle_b']:g} beta={cfg['muscle_beta']:g}"
                   if cfg['control'] == 'muscle' else '')
        message = f"{cfg['mode']} run started ({length}, ~{waveform.frequency_hz:.2f} Hz{control})"
        self.on_log('info', message)
        return message

    def stop(self, wait=False):
        """Ends the current run early (the tail returns to the center). Returns True if one was running."""
        was_running = self.running
        self._stop_event.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=5.0)
        return was_running

    def wait(self, timeout=None):
        """Blocks until the current run has finished."""
        if self._thread is not None:
            self._thread.join(timeout)

    def close(self):
        self.disconnect()

    # ---- control loop (own thread)
    def _run(self, cfg, waveform):
        motor = self.motor
        dt = 1.0 / cfg['control_rate_hz']
        samples = failed_reads = failed_in_a_row = 0
        by_cycles = cfg['run_mode'] == 'cycles'
        counter = CycleCounter()
        tail_left = None          # cycles mode: samples still to record after the last crossing
        # duration mode: the set time; cycles mode: a safety limit (3x the expected time + 5 s)
        time_limit = (3.0 * (cfg['n_cycles'] + 1) / waveform.frequency_hz + 5.0) if by_cycles \
            else cfg['duration_s']

        muscle = None
        if cfg['control'] == 'muscle':
            center_rad = motor.angle_to_rad(cfg['center_angle'])
            muscle = MuscleModel(cfg['muscle_a'], cfg['muscle_b'], cfg['muscle_beta'], center_rad)
            angle_limit = cfg['amplitude_deg'] + cfg['safety_margin_deg']
            amps_per_nm = 1000.0 / cfg['torque_constant_nm_per_a']     # mA per Nm
            last_step = None
        k = d = f = tau = goal_ma = 0.0
        connection_lost = False

        self.on_running(True)
        t0 = time.perf_counter()
        try:
            with _FineTimer():
                if muscle is not None:
                    motor.use_current_mode()
                    t0 = time.perf_counter()          # the mode switch takes ~0.1 s; start the clock after it
                next_tick = t0
                while not self._stop_event.is_set():
                    t = time.perf_counter() - t0
                    if t >= time_limit:
                        if by_cycles:
                            self.on_log('warn', f'stopped at the safety time limit ({time_limit:.0f} s) after '
                                                f'{counter.complete_cycles} of {cfg["n_cycles"]} cycles')
                        break
                    if tail_left is not None and tail_left <= 0:
                        break

                    unit = waveform.value(t)
                    target = cfg['center_angle'] + cfg['amplitude_deg'] * unit
                    target = max(motor.min_angle, min(motor.max_angle, target))

                    if muscle is None:
                        motor.send_goal(target)        # position control: the motor's PD loop tracks it
                        state = motor.read_state()
                    else:
                        state = motor.read_state()     # impedance: measure first, then command the torque
                        if state is not None:
                            actual, velocity, _ = state
                            if abs(actual - cfg['center_angle']) > angle_limit:
                                self.on_log('error',
                                            f'muscle run aborted: tail at {actual:.1f}° is '
                                            f'{actual - cfg["center_angle"]:+.1f}° from center, beyond '
                                            f'±{angle_limit:g}° (amplitude + safety_margin_deg). '
                                            f'Lower muscle_a (stiffer) or raise safety_margin_deg')
                                break
                            now = time.perf_counter()
                            step = dt if last_step is None else now - last_step
                            last_step = now
                            pos_des = motor.angle_to_rad(target) - center_rad      # relative, like pos_init use
                            if muscle.pos_des_prev == 0.0 and samples == 0:
                                muscle.pos_des_prev = pos_des                      # no velocity spike at the start
                            muscle.calculate(pos_des, motor.angle_to_rad(actual),
                                             motor.velocity_to_rad_s(velocity), step)
                            tau = float(muscle.get_torque())
                            k, d, f = float(muscle.K), float(muscle.D), float(muscle.F)
                            wanted_ma = tau * amps_per_nm
                            goal_ma = motor.send_current(max(-cfg['max_current_ma'],
                                                             min(cfg['max_current_ma'], wanted_ma)))

                    if state is None:
                        failed_reads += 1
                        failed_in_a_row += 1
                        if failed_in_a_row >= MAX_FAILED_READS:
                            self.on_log('error', f'run aborted: the motor did not answer {failed_in_a_row} reads '
                                                 f'in a row (power off or cable loose?)')
                            break
                    else:
                        failed_in_a_row = 0
                        actual, velocity, current = state
                        self.on_sample(Sample(
                            t=t, mode=cfg['mode'], control=cfg['control'], target_angle_deg=target,
                            actual_angle_deg=actual, velocity_raw=velocity, current_ma=current,
                            frequency_hz=waveform.frequency_hz, phi=waveform.phi,
                            stiffness_k=k, damping_d=d, feedforward_f=f, torque_cmd_nm=tau,
                            goal_current_ma=goal_ma))
                        samples += 1
                        if by_cycles:   # count only delivered samples: they are what gets cut later
                            if tail_left is None:
                                counter.update(unit)
                                if counter.complete_cycles >= cfg['n_cycles']:
                                    tail_left = TAIL_SAMPLES
                            else:
                                tail_left -= 1

                    # Fixed-schedule timing: the loop rate doesn't drift
                    next_tick += dt
                    if time.perf_counter() - next_tick > dt:
                        # fell behind (e.g. a slow read): skip the missed ticks instead of
                        # bursting to catch up, so the samples stay evenly spaced
                        next_tick = time.perf_counter()
                    else:
                        _sleep_until(next_tick)
        except serial.SerialException as error:
            connection_lost = True
            self.on_log('error', f'run aborted: lost the connection to {self.device} ({error})')
        except Exception as error:   # keep the program alive and report what went wrong
            self.on_log('error', f'run aborted: {error!r}')
        finally:
            if not connection_lost:
                try:
                    if muscle is not None:
                        motor.send_current(0.0)
                        motor.use_position_mode(cfg['center_angle'])
                    else:
                        motor.send_goal(cfg['center_angle'])
                except serial.SerialException as error:
                    connection_lost = True
                    self.on_log('error', f'lost the connection to {self.device} ({error})')
                except Exception as error:
                    self.on_log('error', f'could not return the tail to position control: {error!r}')
            if connection_lost:
                motor.close()
            elapsed = time.perf_counter() - t0
            rate = samples / elapsed if elapsed > 0 else 0.0
            cycles_note = f'{counter.complete_cycles} cycles, ' if by_cycles else ''
            self.on_log('info', f'run finished: {cycles_note}{samples} samples in {elapsed:.1f} s '
                                f'({rate:.0f} Hz), {failed_reads} failed reads')
            if elapsed > 1.0 and rate < 0.95 * cfg['control_rate_hz']:
                self.on_log('warn', f'loop reached {rate:.0f} Hz, below the {cfg["control_rate_hz"]:g} Hz target '
                                    f'(check the USB latency timer: see README)')
            self.on_running(False)
