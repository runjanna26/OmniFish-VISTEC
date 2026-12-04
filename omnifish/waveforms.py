"""Tail motion patterns. Both return a unit-amplitude value for elapsed time t (seconds);
the controller scales it by amplitude_deg and shifts it by center_angle."""
import math

import numpy as np

# |reference| below this fraction of the amplitude counts as exactly 0 when looking for cycle starts.
# Without it the very first sample (the wave starts at the center) can look like a crossing or not
# depending on rounding. Shared by the controller's cycle counter and the offline cycle cut.
ZERO_SNAP = 0.01


class CycleCounter:
    """Counts rising zero-crossings with OnlineGaitSegmenter's rule (previous < 0 <= current,
    previous starts at 0). A cycle is complete at every crossing after the first one, so a run
    that stops right after crossing N+1 holds exactly N complete cycles."""

    def __init__(self):
        self.previous = 0.0
        self.crossings = 0

    def update(self, unit_value):
        value = 0.0 if abs(unit_value) < ZERO_SNAP else unit_value
        if self.previous < 0.0 <= value:
            self.crossings += 1
        self.previous = value

    @property
    def complete_cycles(self):
        return max(0, self.crossings - 1)


class SineWave:
    phi = 0.0

    def __init__(self, frequency_hz):
        if frequency_hz <= 0:
            raise ValueError(f'frequency_hz must be > 0 (got {frequency_hz})')
        self.frequency_hz = frequency_hz

    def value(self, t):
        return math.sin(2.0 * math.pi * self.frequency_hz * t)


class SO2CPG:
    """Two-neuron SO(2) oscillator, stepped in real time at rate_hz (open loop, fixed phi).

        o(n+1) = tanh(W o(n)),   W = alpha * [[cos phi,  sin phi],
                                              [-sin phi, cos phi]]

    The first neuron's output is divided by its steady-state peak, so the output has unit
    amplitude. Between steps the last value is held; a slow loop catches up step by step.
    """

    def __init__(self, alpha, phi, rate_hz, initial=(0.2, 0.2)):
        if alpha * math.cos(phi) <= 1.0:
            raise ValueError(f'CPG needs alpha * cos(phi) > 1 to oscillate (got {alpha * math.cos(phi):.3f})')
        if rate_hz <= 0:
            raise ValueError(f'cpg_rate_hz must be > 0 (got {rate_hz})')
        self.phi = phi
        self.period = 1.0 / rate_hz
        self.frequency_hz = phi * rate_hz / (2.0 * math.pi)
        self.weights = alpha * np.array([[math.cos(phi), math.sin(phi)],
                                         [-math.sin(phi), math.cos(phi)]])
        self.initial = np.array(initial, dtype=float)
        self.scale = self._steady_state_peak()
        self.state = self.initial.copy()
        self.next_step = 0.0

    def _steady_state_peak(self, transient_steps=2000, window_steps=2000):
        o = self.initial.copy()
        for _ in range(transient_steps):
            o = np.tanh(self.weights @ o)
        peak = 0.0
        for _ in range(window_steps):
            o = np.tanh(self.weights @ o)
            peak = max(peak, abs(o[0]))
        return peak

    def value(self, t):
        while t >= self.next_step:
            self.state = np.tanh(self.weights @ self.state)
            self.next_step += self.period
        return float(self.state[0] / self.scale)
