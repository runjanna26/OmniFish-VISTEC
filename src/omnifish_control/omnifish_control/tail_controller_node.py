"""ROS 2 node for the OmniFish tail.

A run commands a sine wave or an SO(2) CPG around center_angle and publishes every control-loop
sample on /tail/samples (omnifish_interfaces/TailSample). Run length (run_mode):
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
Record runs with `ros2 bag record /tail/samples`, or launch with record:=true.

Services (std_srvs/Trigger):
  /tail/start   start one run (motion parameters are re-read, so `ros2 param set` works between runs)
  /tail/stop    end the current run early

Topics:
  /tail/samples  (omnifish_interfaces/TailSample)  one message per control-loop step
  /tail/running  (std_msgs/Bool, latched)           true while a run is in progress
"""
import threading
import time

import rclpy
from omnifish_interfaces.msg import TailSample
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from .muscle_model import MuscleModel
from .tail_motor import TailMotor, TailMotorError, usb_latency_timer
from .waveforms import SO2CPG, CycleCounter, SineWave

RUN_MODES = ('duration', 'cycles')
CONTROLS = ('position', 'muscle')
TAIL_SAMPLES = 5    # cycles mode: keep recording a few samples after the last crossing so the
                    # offline cut (estimated center) sees that crossing too

MOTOR_PARAMS = dict(
    device='/dev/ttyUSB0',
    baudrate=1_000_000,
    dxl_id=1,
    position_p_gain=800,
    position_d_gain=3000,
    min_angle=0.0,
    max_angle=180.0,
)
MOTION_PARAMS = dict(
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
NODE_PARAMS = dict(autostart=False)


class TailControllerNode(Node):
    def __init__(self):
        super().__init__('tail_controller')
        any_type = ParameterDescriptor(dynamic_typing=True)   # accept 87 as well as 87.0 in YAML
        for name, default in {**MOTOR_PARAMS, **MOTION_PARAMS, **NODE_PARAMS}.items():
            self.declare_parameter(name, default, any_type)

        m = self._read(MOTOR_PARAMS)
        self.motor = TailMotor(m['device'], m['baudrate'], m['dxl_id'], m['min_angle'], m['max_angle'])
        self.motor.open(m['position_p_gain'], m['position_d_gain'], self._read(MOTION_PARAMS)['center_angle'])

        self.publisher = self.create_publisher(TailSample, 'tail/samples', 100)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.running_publisher = self.create_publisher(Bool, 'tail/running', latched)
        self.running_publisher.publish(Bool(data=False))
        self.create_service(Trigger, 'tail/start', self._on_start)
        self.create_service(Trigger, 'tail/stop', self._on_stop)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None

        self.get_logger().info(f'tail motor {self.motor.model_name} ready on {m["device"]} - call /tail/start to run')
        latency_ms, latency_path = usb_latency_timer(m['device'])
        if latency_ms is not None and latency_ms > 1:
            self.get_logger().warn(
                f'USB latency timer of {m["device"]} is {latency_ms} ms: the loop cannot run faster than '
                f'~{1000 / latency_ms:.0f} Hz. Fix: echo 1 | sudo tee {latency_path}  '
                f'(permanent: install config/99-dynamixel-latency.rules, see the file)')
        if self.get_parameter('autostart').value:
            self._start_run()

    def _read(self, defaults):
        values = {}
        for name, default in defaults.items():
            value = self.get_parameter(name).value
            values[name] = type(default)(value) if isinstance(default, (int, float)) else value
        return values

    # ---- Services ----
    def _on_start(self, request, response):
        response.success, response.message = self._start_run()
        return response

    def _on_stop(self, request, response):
        running = self._thread is not None and self._thread.is_alive()
        self._stop_event.set()
        response.success = running
        response.message = 'stopping run' if running else 'no run in progress'
        return response

    def _start_run(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False, 'a run is already in progress'
            cfg = self._read(MOTION_PARAMS)
            try:
                if cfg['mode'] == 'sine':
                    waveform = SineWave(cfg['frequency_hz'])
                elif cfg['mode'] == 'cpg':
                    waveform = SO2CPG(cfg['cpg_alpha'], cfg['cpg_phi'], cfg['cpg_rate_hz'])
                else:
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
            except ValueError as error:
                self.get_logger().error(str(error))
                return False, str(error)

            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, args=(cfg, waveform), daemon=True)
            self._thread.start()
        if cfg['run_mode'] == 'cycles':
            length = (f"{cfg['n_cycles']} cycles + warm-up, "
                      f"≈{(cfg['n_cycles'] + 1) / waveform.frequency_hz:.1f} s")
        else:
            length = f"{cfg['duration_s']:g} s"
        control = (f", muscle a={cfg['muscle_a']:g} b={cfg['muscle_b']:g} beta={cfg['muscle_beta']:g}"
                   if cfg['control'] == 'muscle' else '')
        message = f"{cfg['mode']} run started ({length}, ~{waveform.frequency_hz:.2f} Hz{control})"
        self.get_logger().info(message)
        return True, message

    # ---- Control loop (own thread, so ROS callbacks never delay it) ----
    def _run(self, cfg, waveform):
        motor = self.motor
        dt = 1.0 / cfg['control_rate_hz']
        samples = failed_reads = 0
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

        self.running_publisher.publish(Bool(data=True))
        t0 = time.perf_counter()
        try:
            if muscle is not None:
                motor.use_current_mode()
                t0 = time.perf_counter()          # the mode switch takes ~0.1 s; start the clock after it
            next_tick = t0
            while not self._stop_event.is_set():
                t = time.perf_counter() - t0
                if t >= time_limit:
                    if by_cycles:
                        self.get_logger().warn(f'stopped at the safety time limit ({time_limit:.0f} s) after '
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
                            self.get_logger().error(
                                f'muscle run aborted: tail at {actual:.1f}° is {actual - cfg["center_angle"]:+.1f}° '
                                f'from center, beyond ±{angle_limit:g}° (amplitude + safety_margin_deg). '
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
                        goal_ma = motor.send_current(max(-cfg['max_current_ma'], min(cfg['max_current_ma'],
                                                                                        wanted_ma)))

                if state is None:
                    failed_reads += 1
                else:
                    actual, velocity, current = state
                    msg = TailSample()
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.mode = cfg['mode']
                    msg.t = t
                    msg.target_angle_deg = target
                    msg.actual_angle_deg = actual
                    msg.velocity_raw = velocity
                    msg.current_ma = current
                    msg.frequency_hz = waveform.frequency_hz
                    msg.phi = waveform.phi
                    msg.control = cfg['control']
                    msg.stiffness_k = k
                    msg.damping_d = d
                    msg.feedforward_f = f
                    msg.torque_cmd_nm = tau
                    msg.goal_current_ma = goal_ma
                    self.publisher.publish(msg)
                    samples += 1
                    if by_cycles:   # count only published samples: they are what gets cut later
                        if tail_left is None:
                            counter.update(unit)
                            if counter.complete_cycles >= cfg['n_cycles']:
                                tail_left = TAIL_SAMPLES
                        else:
                            tail_left -= 1

                # Fixed-schedule timing: the loop rate doesn't drift
                next_tick += dt
                sleep_time = next_tick - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                elif sleep_time < -dt:
                    # fell behind (e.g. a slow read): skip the missed ticks instead of
                    # bursting to catch up, so the samples stay evenly spaced
                    next_tick = time.perf_counter()
        except Exception as error:   # keep the node alive and report what went wrong
            self.get_logger().error(f'run aborted: {error!r}')
        finally:
            try:
                if muscle is not None:
                    motor.send_current(0.0)
                    motor.use_position_mode(cfg['center_angle'])
                else:
                    motor.send_goal(cfg['center_angle'])
            except Exception as error:
                self.get_logger().error(f'could not return the tail to position control: {error!r}')
            elapsed = time.perf_counter() - t0
            if self.context.ok():   # skip when ROS is already shutting down (Ctrl+C)
                self.running_publisher.publish(Bool(data=False))
                rate = samples / elapsed if elapsed > 0 else 0.0
                cycles_note = f'{counter.complete_cycles} cycles, ' if by_cycles else ''
                self.get_logger().info(
                    f'run finished: {cycles_note}{samples} samples in {elapsed:.1f} s '
                    f'({rate:.0f} Hz), {failed_reads} failed reads')
                if elapsed > 1.0 and rate < 0.95 * cfg['control_rate_hz']:
                    self.get_logger().warn(
                        f'loop reached {rate:.0f} Hz, below the {cfg["control_rate_hz"]:g} Hz target '
                        f'(check the USB latency timer warning at startup)')

    def shutdown(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.motor.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TailControllerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except TailMotorError as error:
        rclpy.logging.get_logger('tail_controller').fatal(str(error))
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
