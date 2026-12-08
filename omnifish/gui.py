"""Desktop GUI for the OmniFish tail (PyQt5 + pyqtgraph). Runs the tail itself - no ROS needed.

- Connect to the Dynamixel (COM port picker, or auto-detect the U2D2)
- Motion settings with sliders and fine -/+ steps; only the selected mode's settings are shown
- Start / stop runs
- Live plots of angle (target vs. actual), velocity, current and the muscle model's K, D, torque
- Record runs to CSV under a file name you choose, cut them into cycles (JSON), compare trials
- Classify every tail-beat cycle live with a trained ESN model (classifier/esn_classifier.py)

Run:  python -m omnifish            (or: python -m omnifish.gui --config my.yaml)
"""
import argparse
import collections
import json
import math
import os
import queue
import signal
import sys
import threading
import time
import traceback

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from .config import DEFAULT_CONFIG, DEFAULT_RECORDING_DIR, MOTION_DEFAULTS, MOTOR_DEFAULTS, load_config
from .controller import TailController, print_log
from .cycles import cut_cycles, cycles_json_path, export_cycles
from .esn import EsnModel, LiveClassifier
from .paths import long_path, replace_file
from .recording import Recorder, is_recording, load_trials, stamped
from .tail_motor import list_serial_ports

VELOCITY_RPM_PER_UNIT = 0.229
PLOT_WINDOWS_S = (2, 5, 10, 20, 30)
# ---- theme (light)
BG, CARD, FIELD, BORDER = '#f4f6f9', '#ffffff', '#f8fafc', '#e2e8f0'
TEXT, MUTED, DIM = '#0f172a', '#64748b', '#a3aebf'
ACCENT, ACCENT_HOVER, ACCENT_SOFT = '#2563eb', '#1d4ed8', '#eff6ff'
GREEN, RED, ORANGE, PURPLE, CYAN = '#16a34a', '#dc2626', '#ea580c', '#7c3aed', '#0891b2'
HOVER, PRESSED, RED_SOFT = '#f1f5f9', '#e2e8f0', '#fef2f2'
K_COLOR, D_COLOR, F_COLOR = '#db2777', '#ca8a04', '#475569'   # impedance traces
# distinct trace colours for comparing trials on a white background
TRIAL_COLORS = ['#2563eb', '#dc2626', '#16a34a', '#ea580c', '#7c3aed', '#0891b2',
                '#db2777', '#ca8a04', '#475569', '#0d9488', '#9333ea', '#65a30d']

STYLE = f"""
* {{ font-size: 10pt; }}
QWidget {{ background: {BG}; color: {TEXT}; }}
QLabel, QCheckBox, QSlider {{ background: transparent; }}
QWidget[clear="true"] {{ background: transparent; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; }}
QLabel#cardTitle {{ color: {MUTED}; font-size: 8.5pt; font-weight: 700; letter-spacing: 1.5px; }}
QLabel#appTitle {{ font-size: 15pt; font-weight: 700; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#hint {{ color: {MUTED}; font-size: 9pt; }}
QLabel#pill {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 13px; padding: 4px 12px; }}
QLabel#tileTitle {{ color: {MUTED}; font-size: 8.5pt; }}
QLabel#tileValue {{ font-size: 16pt; font-weight: 700; }}
QLineEdit, QDoubleSpinBox, QSpinBox {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 5px 8px;
    selection-background-color: {ACCENT}; selection-color: white; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 5px 8px; }}
QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ background: {HOVER}; }}
QPushButton:pressed {{ background: {PRESSED}; }}
QPushButton:disabled {{ color: {DIM}; background: {FIELD}; border-color: {BORDER}; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; font-weight: 700; padding: 10px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: #bfd3fb; color: white; }}
QPushButton#stop {{ font-weight: 700; padding: 10px; }}
QPushButton#record {{ background: {CARD}; border: 1.5px solid {RED}; color: {RED}; font-weight: 700; padding: 10px; }}
QPushButton#record:hover {{ background: {RED_SOFT}; }}
QPushButton#record[recording="true"] {{ background: {RED}; color: white; }}
QPushButton#step {{ min-width: 30px; max-width: 30px; min-height: 26px; padding: 0; font-size: 12pt; font-weight: 700; border-radius: 13px; }}
QPushButton#icon {{ padding: 0; min-width: 36px; max-width: 36px; }}
QPushButton#seg {{ border-radius: 8px; padding: 6px 12px; background: {FIELD}; color: {MUTED}; }}
QPushButton#seg:hover {{ background: {HOVER}; color: {TEXT}; }}
QPushButton#seg:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 700; }}
QPushButton#chip {{ border-radius: 12px; padding: 4px 12px; background: {FIELD}; color: {MUTED}; }}
QPushButton#chip:checked {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; color: {ACCENT}; font-weight: 600; }}
QPushButton#link {{ background: transparent; border: none; color: {MUTED}; padding: 2px 0; text-align: left; }}
QPushButton#link:hover {{ color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; border: 2px solid {ACCENT}; width: 14px; height: 14px; margin: -7px 0; border-radius: 9px; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT_SOFT}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 5px; border: 1px solid #cbd5e1; background: {CARD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 18px; margin-right: 4px;
               border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
QListWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 4px; outline: none; }}
QListWidget::item {{ padding: 6px 4px; border-radius: 6px; }}
QListWidget::item:hover {{ background: {HOVER}; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QListWidget::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid #cbd5e1; background: {CARD}; }}
QListWidget::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QTableWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; gridline-color: {BORDER};
               selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QHeaderView::section {{ background: {FIELD}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
                       padding: 6px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {FIELD}; border: none; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #cbd5e1; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; }}
QScrollBar::handle:horizontal {{ background: #cbd5e1; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {BORDER}; border-radius: 3px; }}
QToolTip {{ background: {TEXT}; color: white; border: none; padding: 5px 8px; border-radius: 6px; }}
"""


def _settings_path():
    if sys.platform.startswith('win'):
        base = os.environ.get('APPDATA') or os.path.expanduser('~')
    else:
        base = os.environ.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config')
    return os.path.join(base, 'omnifish', 'tail_gui.json')


SETTINGS_PATH = _settings_path()


# ================================================================ link to the controller
class LiveState:
    """What the controller thread reports, read by the Qt thread every frame."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.samples = collections.deque(maxlen=60_000)   # (t, target, actual, velocity_rpm, current_mA, K, D, F, tau)
        self.latest = None
        self.sample_count = 0
        self.running = False
        self.events = queue.Queue()                        # read by the Qt thread
        self.classifier = LiveClassifier(lambda result: self.events.put(('classified', result)))

    # controller callbacks (controller thread)
    def on_sample(self, s):
        self.recorder.write(s)
        self.classifier.feed(s)                            # only a queue.put; classified in its own thread
        self.samples.append((s.t, s.target_angle_deg, s.actual_angle_deg,
                             s.velocity_raw * VELOCITY_RPM_PER_UNIT, s.current_ma,
                             s.stiffness_k, s.damping_d, s.feedforward_f, s.torque_cmd_nm))
        self.latest = s
        self.sample_count += 1

    def on_running(self, running):
        if running:
            self.samples.clear()
            self.latest = None
            self.classifier.begin()
        else:
            self.classifier.end()
        self.running = running
        self.events.put(('running', running))

    def on_log(self, level, text):
        print_log(level, text)
        self.events.put(('log', level, text))


# ================================================================ widgets
def card(title=None):
    frame = QtWidgets.QFrame()
    frame.setObjectName('card')
    layout = QtWidgets.QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 16)
    layout.setSpacing(10)
    if title:
        label = QtWidgets.QLabel(title.upper())
        label.setObjectName('cardTitle')
        layout.addWidget(label)
    return frame, layout


def clear(widget):
    """Let a plain container show the card behind it instead of the window background."""
    widget.setProperty('clear', True)
    return widget


def label(text, name=None):
    widget = QtWidgets.QLabel(text)
    if name:
        widget.setObjectName(name)
    return widget


class ParamSlider(QtWidgets.QWidget):
    """Title + editable value, and a slider with -/+ buttons for fine steps (hold to repeat)."""
    valueChanged = QtCore.pyqtSignal(float)

    def __init__(self, title, unit, minimum, maximum, step, value, decimals):
        super().__init__()
        clear(self)
        self.step = step
        self._updating = False

        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setSuffix(f' {unit}' if unit else '')
        self.spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.spin.setAlignment(QtCore.Qt.AlignRight)
        self.spin.setKeyboardTracking(False)
        self.spin.setFixedWidth(104)

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setCursor(QtCore.Qt.PointingHandCursor)
        self.minus = self._step_button('−', -1)
        self.plus = self._step_button('+', +1)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(label(title))
        top.addStretch()
        top.addWidget(self.spin)
        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(8)
        bottom.addWidget(self.minus)
        bottom.addWidget(self.slider, 1)
        bottom.addWidget(self.plus)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addLayout(bottom)

        self.set_range(minimum, maximum)
        self.spin.valueChanged.connect(self._from_spin)
        self.slider.valueChanged.connect(self._from_slider)
        self.set_value(value)

    def _step_button(self, text, direction):
        button = QtWidgets.QPushButton(text)
        button.setObjectName('step')
        button.setAutoRepeat(True)
        button.setAutoRepeatDelay(350)
        button.setAutoRepeatInterval(70)
        button.setToolTip(f'{"+" if direction > 0 else "−"}{self.step:g} (hold to repeat)')
        button.clicked.connect(lambda: self.spin.setValue(self.spin.value() + direction * self.step))
        return button

    def set_range(self, minimum, maximum):
        self.minimum, self.maximum = minimum, maximum
        self.spin.setRange(minimum, maximum)
        self.slider.setRange(0, round((maximum - minimum) / self.step))
        self.slider.setPageStep(max(1, self.slider.maximum() // 20))

    def value(self):
        return self.spin.value()

    def set_value(self, value):
        if value < self.minimum or value > self.maximum:   # widen the range for values from the config
            self.set_range(min(value, self.minimum), max(value, self.maximum))
        self.spin.setValue(value)
        self._from_spin(self.spin.value())

    def _from_spin(self, value):
        if self._updating:
            return
        self._updating = True
        self.slider.setValue(round((value - self.minimum) / self.step))
        self._updating = False
        self.valueChanged.emit(value)

    def _from_slider(self, index):
        if self._updating:
            return
        self._updating = True
        self.spin.setValue(self.minimum + index * self.step)
        self._updating = False
        self.valueChanged.emit(self.spin.value())


def spin_box(minimum, maximum, step, value, decimals, suffix=''):
    spin = QtWidgets.QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setValue(value)
    spin.setSuffix(suffix)
    spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)   # type, arrow keys or mouse wheel
    spin.setAlignment(QtCore.Qt.AlignRight)
    spin.setFixedWidth(104)
    return spin


class Tile(QtWidgets.QFrame):
    def __init__(self, title, color):
        super().__init__()
        self.setObjectName('card')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        dot = label('●')
        dot.setStyleSheet(f'color: {color}; font-size: 8pt;')
        head.addWidget(dot)
        head.addWidget(label(title, 'tileTitle'))
        head.addStretch()
        layout.addLayout(head)
        self.value = label('—', 'tileValue')
        layout.addWidget(self.value)

    def set(self, text):
        self.value.setText(text)


# ================================================================ loading recordings
# Columns of a loaded trial (DATA_COLUMNS): t, target, actual, velocity_raw, current_mA,
# K, D, F, torque_cmd, goal_current (impedance columns are NaN for recordings made before they existed)
SENSORS = [  # key, button text, axis label, extractor
    ('actual', 'Actual angle', 'Actual angle (°)', lambda d: d[:, 2]),
    ('target', 'Target angle', 'Target angle (°)', lambda d: d[:, 1]),
    ('error', 'Tracking error', 'Actual − target (°)', lambda d: d[:, 2] - d[:, 1]),
    ('velocity', 'Velocity', 'Velocity (rpm)', lambda d: d[:, 3] * VELOCITY_RPM_PER_UNIT),
    ('current', 'Current', 'Current (mA)', lambda d: d[:, 4]),
    ('stiffness', 'Stiffness K', 'Stiffness K (Nm/rad)', lambda d: d[:, 5]),
    ('damping', 'Damping D', 'Damping D (Nm·s/rad)', lambda d: d[:, 6]),
    ('feedforward', 'Feedforward F', 'Feedforward F (Nm)', lambda d: d[:, 7]),
    ('torque', 'Torque cmd', 'Torque command τ (Nm)', lambda d: d[:, 8]),
]


def _dot_icon(color):
    pixmap = QtGui.QPixmap(14, 14)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setBrush(QtGui.QColor(color))
    painter.setPen(QtCore.Qt.NoPen)
    painter.drawEllipse(2, 2, 10, 10)
    painter.end()
    return QtGui.QIcon(pixmap)


class ComparePage(QtWidgets.QWidget):
    """Overlay one sensor from several recorded trials, over time or per tail-beat cycle."""
    TIME_HEADERS = ['Trial', 'Samples', 'Duration (s)', 'Rate (Hz)', 'Mean', 'Min', 'Max', 'RMS']
    CYCLE_HEADERS = ['Trial', 'Cycles', 'Period (s)', 'Samples / cycle', 'Mean', 'Min', 'Max', 'RMS']

    def __init__(self, folder_getter, say):
        super().__init__()
        self.folder_getter, self.say = folder_getter, say
        self.trials = []          # dicts: name, path, data, color, item, cycles (cut lazily)
        self.sources = set()      # paths already loaded
        self.sensor = 'actual'
        self.view = 'time'        # 'time' | 'cycles'
        self.color_index = 0

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.setHandleWidth(10)
        split.addWidget(self._build_trial_card())
        split.addWidget(self._build_plot_card())
        split.setStretchFactor(1, 1)
        split.setSizes([360, 980])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(split)

    # ---- layout
    def _build_trial_card(self):
        frame, layout = card('Trials')
        frame.setMinimumWidth(300)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        for text, tip, slot in (('Scan folder', 'Load every recording in the recording folder', self.scan_folder),
                                ('Add…', 'Add CSV files or recording folders', self.add_dialog)):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)

        self.list = QtWidgets.QListWidget()
        self.list.setIconSize(QtCore.QSize(14, 14))
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list.itemChanged.connect(lambda _: self.redraw())
        layout.addWidget(self.list, 1)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        for text, slot in (('All', lambda: self._check_all(True)), ('None', lambda: self._check_all(False)),
                           ('Remove', self.remove_selected)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(label('Tick trials to overlay them. Recordings that hold several runs '
                               'are split into one trial per run.', 'hint'))
        layout.itemAt(layout.count() - 1).widget().setWordWrap(True)
        return frame

    def _build_plot_card(self):
        frame, layout = card()
        toolbar = QtWidgets.QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(label('COMPARE', 'cardTitle'))
        toolbar.addSpacing(16)
        toolbar.addWidget(label('Sensor', 'muted'))
        group = QtWidgets.QButtonGroup(self)
        self.sensor_buttons = {}
        for key, text, _, _ in SENSORS:
            button = QtWidgets.QPushButton(text)
            button.setObjectName('seg')
            button.setCheckable(True)
            button.setChecked(key == self.sensor)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda _, k=key: self._set_sensor(k))
            self.sensor_buttons[key] = button
            group.addButton(button)
            toolbar.addWidget(button)
        toolbar.addStretch()
        reset = QtWidgets.QPushButton('Reset zoom')
        reset.setToolTip('Scroll to zoom, drag to pan, right-click to export the plot')
        reset.clicked.connect(lambda: self.plot.enableAutoRange())
        toolbar.addWidget(reset)
        layout.addLayout(toolbar)

        # view + cycle export
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(label('View', 'muted'))
        view_group = QtWidgets.QButtonGroup(self)
        self.view_buttons = {}
        for key, text, tip in (('time', 'Time', 'Whole trials over time'),
                               ('cycles', 'Cycles', 'Every tail-beat cycle over 0–100 % of the cycle; '
                                                    'thin = single cycles, bold = mean, band = ±1 std')):
            button = QtWidgets.QPushButton(text)
            button.setObjectName('seg')
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda _, k=key: self.set_view(k))
            self.view_buttons[key] = button
            view_group.addButton(button)
            row.addWidget(button)
        self.view_buttons[self.view].setChecked(True)
        row.addSpacing(10)
        row.addWidget(label('Cycles start at each rising zero-crossing of the commanded wave', 'hint'))
        row.addStretch()
        row.addWidget(label('Points / cycle', 'muted'))
        self.points_spin = QtWidgets.QSpinBox()
        self.points_spin.setRange(0, 2000)
        self.points_spin.setValue(100)
        self.points_spin.setSpecialValueText('raw')
        self.points_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)   # type, arrows or wheel
        self.points_spin.setToolTip('Each exported cycle is resampled to this many points (0 = raw samples)')
        self.points_spin.setAlignment(QtCore.Qt.AlignRight)
        self.points_spin.setFixedWidth(80)
        row.addWidget(self.points_spin)
        export = QtWidgets.QPushButton('Export cycles to JSON')
        export.setObjectName('primary')
        export.setToolTip('One <trial>_cycles.json per ticked trial (all its cycles), saved in its recording folder')
        export.setCursor(QtCore.Qt.PointingHandCursor)
        export.clicked.connect(self.export_ticked)
        row.addWidget(export)
        layout.addLayout(row)

        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel('bottom', 'time (s)')
        self.plot.getAxis('left').setWidth(64)
        for axis in ('left', 'bottom'):
            self.plot.getAxis(axis).setPen(pg.mkPen(BORDER))
            self.plot.getAxis(axis).setTextPen(pg.mkPen(MUTED))
        self.plot.getPlotItem().setDownsampling(auto=True, mode='peak')
        self.plot.getPlotItem().setClipToView(True)
        self.legend = self.plot.addLegend(offset=(-10, 8), labelTextColor=TEXT)
        self.legend.setBrush(pg.mkBrush(255, 255, 255, 220))
        self.legend.setPen(pg.mkPen(BORDER))

        self.table = QtWidgets.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(self.TIME_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for col in range(1, 8):
            self.table.horizontalHeader().setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeToContents)

        plots = clear(QtWidgets.QSplitter(QtCore.Qt.Vertical))
        plots.setHandleWidth(8)
        plots.addWidget(self.plot)
        plots.addWidget(self.table)
        plots.setSizes([560, 200])
        layout.addWidget(plots, 1)
        self._set_sensor(self.sensor)
        return frame

    # ---- trials
    def add_paths(self, paths, checked=True, quiet=False):
        added, errors = 0, []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            for path in paths:
                key = os.path.normpath(path[:-len('.db3')] if path.endswith('.db3') else path)
                if key in self.sources:
                    continue
                try:
                    trials = load_trials(path)
                except Exception as error:
                    errors.append(f'{os.path.basename(path)}: {error}')
                    continue
                self.sources.add(key)
                for name, data in trials:
                    self._add_trial(name, path, data, checked)
                    added += 1
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.redraw()
        if quiet:
            pass
        elif errors:
            self.say('Could not load ' + '; '.join(errors[:3]) + (' …' if len(errors) > 3 else ''), True)
        elif added:
            self.say(f'Loaded {added} trial{"s" if added != 1 else ""}')
        return added

    def _add_trial(self, name, path, data, checked):
        color = TRIAL_COLORS[self.color_index % len(TRIAL_COLORS)]
        self.color_index += 1
        item = QtWidgets.QListWidgetItem(_dot_icon(color), name)
        item.setToolTip(path)
        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
        self.list.blockSignals(True)
        item.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
        self.list.addItem(item)
        self.list.blockSignals(False)
        self.trials.append(dict(name=name, path=path, data=data, color=color, item=item))

    def scan_folder(self):
        folder = os.path.expanduser(self.folder_getter().strip())
        if not os.path.isdir(folder):
            return self.say(f'Folder not found: {folder}', True)
        entries = [os.path.join(folder, e) for e in os.listdir(folder)]
        paths = sorted((p for p in entries if is_recording(p)), key=os.path.getmtime)
        if not paths:
            return self.say(f'No recordings in {folder}', True)
        if self.add_paths(paths, checked=False) == 0 and not self.trials:
            return
        self.say(f'{len(self.trials)} trials from {folder} — tick the ones to compare')

    def add_dialog(self):
        start = self.folder_getter()
        menu = QtWidgets.QMenu(self)
        files = menu.addAction('CSV files…')
        folder = menu.addAction('Recording folder…')
        choice = menu.exec_(QtGui.QCursor.pos())
        if choice is files:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Add CSV recordings', start, 'CSV (*.csv)')
            self.add_paths(paths)
        elif choice is folder:
            path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Add a recording folder', start)
            if path:
                self.add_paths([path])

    def remove_selected(self):
        selected = {id(item) for item in self.list.selectedItems()}
        if not selected:
            return self.say('Select trials in the list to remove them')
        keep = []
        for trial in self.trials:
            if id(trial['item']) in selected:
                self.list.takeItem(self.list.row(trial['item']))
                self.sources.discard(os.path.normpath(trial['path']))
            else:
                keep.append(trial)
        self.trials = keep
        self.redraw()

    def _check_all(self, checked):
        self.list.blockSignals(True)
        for trial in self.trials:
            trial['item'].setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
        self.list.blockSignals(False)
        self.redraw()

    # ---- cycles
    @staticmethod
    def _cycles(trial):
        if trial.get('cycles') is None:
            trial['cycles'] = cut_cycles(trial['data'])
        return trial['cycles']

    def export_trials(self, trials):
        """Writes one <trial>_cycles.json per trial. Returns (cycles written, json files)."""
        total, files = 0, []
        for trial in trials:
            json_path = cycles_json_path(trial['path'], trial['name'])
            total += export_cycles(trial['name'], trial['data'], json_path, self.points_spin.value(),
                                   cycles=self._cycles(trial), source=trial['path'])
            files.append(json_path)
        return total, files

    def export_path(self, path):
        """Export the cycles of every loaded trial that came from this recording."""
        key = os.path.normcase(os.path.normpath(path))
        trials = [t for t in self.trials if os.path.normcase(os.path.normpath(t['path'])) == key]
        if not trials:
            load_trials(path)           # raises the reason it could not be loaded
            raise RuntimeError('the recording was not loaded')
        return self.export_trials(trials)

    def export_ticked(self):
        ticked = [t for t in self.trials if t['item'].checkState() == QtCore.Qt.Checked]
        if not ticked:
            return self.say('Tick the trials whose cycles you want to export', True)
        try:
            total, files = self.export_trials(ticked)
        except Exception as error:
            print_log('error', f'cycle export failed:\n{traceback.format_exc()}')
            return self.say(f'Export failed: {error}', True)
        where = files[0] if len(files) == 1 else f'{len(files)} *_cycles.json files (one in each recording folder)'
        points = self.points_spin.value()
        self.say(f'Exported {total} cycles from {len(ticked)} trial{"s" if len(ticked) != 1 else ""} '
                 f'({points if points else "raw"} points each) to {where}')

    # ---- drawing
    def _set_sensor(self, key):
        self.sensor = key
        self.sensor_buttons[key].setChecked(True)
        self.redraw()

    def set_view(self, view):
        self.view = view if view in ('time', 'cycles') else 'time'
        self.view_buttons[self.view].setChecked(True)
        self.redraw()

    def _fill_row(self, row, trial, cells):
        for col, text in enumerate(cells):
            cell = QtWidgets.QTableWidgetItem(text)
            if col == 0:
                cell.setIcon(_dot_icon(trial['color']))
                cell.setToolTip(trial['path'])
            else:
                cell.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.table.setItem(row, col, cell)

    @staticmethod
    def _stats(values):
        values = values[np.isfinite(values)]
        if not len(values):
            return ['—'] * 4          # e.g. impedance of a recording made before it was logged
        precision = 2 if np.abs(values).max() >= 1 else 4
        return [f'{values.mean():.{precision}f}', f'{values.min():.{precision}f}',
                f'{values.max():.{precision}f}', f'{np.sqrt(np.mean(values ** 2)):.{precision}f}']

    def redraw(self):
        if not hasattr(self, 'plot'):
            return
        _, _, axis_label, extract = next(s for s in SENSORS if s[0] == self.sensor)
        self.plot.clear()
        self.legend.clear()
        self.plot.setLabel('left', axis_label)
        cycles_view = self.view == 'cycles'
        self.plot.setLabel('bottom', 'cycle (%)' if cycles_view else 'time (s)')
        self.table.setHorizontalHeaderLabels(self.CYCLE_HEADERS if cycles_view else self.TIME_HEADERS)
        shown = [t for t in self.trials if t['item'].checkState() == QtCore.Qt.Checked]
        self.table.setRowCount(len(shown))
        for row, trial in enumerate(shown):
            if cycles_view:
                self._draw_cycles(row, trial, extract)
                continue
            data = trial['data']
            values = extract(data)
            if np.isfinite(values).any():
                self.plot.plot(data[:, 0], values, pen=pg.mkPen(trial['color'], width=2), name=trial['name'],
                               connect='finite')
            duration = data[-1, 0] - data[0, 0]
            self._fill_row(row, trial, [trial['name'], f'{len(data)}', f'{duration:.2f}',
                                        f'{(len(data) - 1) / duration:.0f}' if duration > 0 else '—']
                           + self._stats(values))
        self.plot.enableAutoRange()
        if not shown:
            text = pg.TextItem('Scan the recording folder or add files, then tick trials to compare',
                               color=MUTED, anchor=(0.5, 0.5))
            self.plot.addItem(text)
            text.setPos(0.5, 0.5)
            self.plot.setRange(xRange=(0, 1), yRange=(0, 1))

    def _draw_cycles(self, row, trial, extract, points=101):
        cycles = self._cycles(trial)
        if not cycles:
            self._fill_row(row, trial, [trial['name'], '0', '—', '—', '—', '—', '—', '—'])
            return
        if not all(np.isfinite(extract(c.window)).all() for c in cycles):
            self._fill_row(row, trial, [trial['name'], f'{len(cycles)}', '—', '—', '—', '—', '—', '—'])
            return     # this sensor was not recorded in this trial (older recording)
        # time-based phase: 0 % / 100 % at the exact crossing times (see cycles.py)
        phase = np.linspace(0.0, 100.0, points)
        stack = np.array([c.resample(extract(c.window), points)[1] for c in cycles])
        color = QtGui.QColor(trial['color'])

        # all single cycles as one curve (NaN breaks between cycles) - thin and faint
        xs = np.concatenate([np.append(phase, np.nan) for _ in cycles])
        ys = np.concatenate([np.append(c, np.nan) for c in stack])
        faint = QtGui.QColor(color)
        faint.setAlpha(70)
        self.plot.plot(xs, ys, pen=pg.mkPen(faint, width=1), connect='finite')

        mean, std = stack.mean(axis=0), stack.std(axis=0)
        upper = pg.PlotDataItem(phase, mean + std, pen=pg.mkPen(None))
        lower = pg.PlotDataItem(phase, mean - std, pen=pg.mkPen(None))
        band = QtGui.QColor(color)
        band.setAlpha(40)
        self.plot.addItem(upper)
        self.plot.addItem(lower)
        self.plot.addItem(pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(band)))
        self.plot.plot(phase, mean, pen=pg.mkPen(color, width=3), name=f'{trial["name"]}  (n={len(cycles)})')

        periods = np.array([c.period_s for c in cycles])
        lengths = np.array([len(c) for c in cycles])
        self._fill_row(row, trial, [trial['name'], f'{len(cycles)}',
                                    f'{periods.mean():.3f} ± {periods.std():.3f}', f'{lengths.mean():.0f}']
                       + self._stats(np.concatenate([extract(c.samples) for c in cycles])))


# ================================================================ main window
class ClassifierCard:
    """Live ESN classification of every tail-beat cycle (model: classifier/esn_classifier.py → .npz).
    While recording, each prediction is also written to <recording>/<name>_predictions.csv."""

    PREDICTION_HEADER = ['cycle', 'start_s', 'period_s', 'samples', 'predicted', 'confidence']

    def __init__(self, classifier, say):
        self.classifier, self.say = classifier, say
        self.model_path = ''
        self.counts = collections.Counter()
        self.latest = None
        self.predictions_path = None

        self.frame, layout = card('Cycle classifier')
        row = QtWidgets.QHBoxLayout()
        self.model_label = label('No model loaded', 'muted')
        self.model_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        load = QtWidgets.QPushButton('Load model…')
        load.setToolTip('ESN model (.npz) made by classifier/esn_classifier.py')
        load.clicked.connect(self._browse)
        row.addWidget(self.model_label, 1)
        row.addWidget(load)
        layout.addLayout(row)
        self.info_label = label('Train one with classifier/esn_classifier.py, then load its esn_model.npz',
                                'hint')
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        self.enable_check = QtWidgets.QCheckBox('Classify each cycle during runs')
        self.enable_check.setToolTip('Every complete tail-beat cycle (zero-crossing to zero-crossing of the '
                                     'command) is classified in the background; the run is not slowed down')
        self.enable_check.setEnabled(False)
        self.enable_check.toggled.connect(self._enable)
        layout.addWidget(self.enable_check)

        result_row = QtWidgets.QHBoxLayout()
        self.result_label = QtWidgets.QLabel('—')
        self.result_label.setStyleSheet(f'font-size: 20pt; font-weight: 700; color: {DIM};')
        self.detail_label = label('', 'hint')
        self.detail_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        result_row.addWidget(self.result_label)
        result_row.addStretch()
        result_row.addWidget(self.detail_label)
        layout.addLayout(result_row)
        self.counts_label = label('', 'muted')
        self.counts_label.setTextFormat(QtCore.Qt.RichText)
        self.counts_label.setWordWrap(True)
        layout.addWidget(self.counts_label)

    # ---- model
    def _browse(self):
        start = os.path.dirname(self.model_path) if self.model_path else os.path.join(
            os.path.dirname(DEFAULT_RECORDING_DIR), 'classifier', 'results')
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.frame, 'Load ESN model', start, 'ESN model (*.npz)')
        if path and self.load(path):
            self.enable_check.setChecked(True)

    def load(self, path, quiet=False):
        try:
            model = EsnModel.load(path)
        except Exception as error:
            self.say(f'Could not load the classifier model: {error}', error=True)
            return False
        self.classifier.model = model
        self.model_path = path
        self.model_label.setText(os.path.basename(path))
        self.model_label.setToolTip(path)
        info = model.info
        recordings = info.get('recordings', [])
        trained = (f'\nTrained on {sum(r.get("cycles", 0) for r in recordings)} cycles of '
                   f'{len(recordings)} recordings' if recordings else '')
        if info.get('cv_accuracy_pct') is not None:
            trained += f' · cross-validated {info["cv_accuracy_pct"]:g} %'
        self.info_label.setText(model.describe() + trained)
        self.info_label.setToolTip('\n'.join(f'{r.get("recording")}: {r.get("label")}, {r.get("cycles")} cycles'
                                             for r in recordings))
        self.enable_check.setEnabled(True)
        self.reset()
        if not quiet:
            self.say(f'Classifier model loaded: {os.path.basename(path)} ({" / ".join(model.classes)})')
        return True

    def _enable(self, on):
        self.classifier.enabled = on
        self._show()

    @property
    def active(self):
        return self.classifier.active

    # ---- runs and results
    def reset(self):
        self.counts = collections.Counter()
        self.latest = None
        self._show()

    def start_run(self, recording_folder):
        """A run started (Qt thread). recording_folder: where to write the predictions, or None."""
        self.reset()
        self.predictions_path = self._predictions_file(recording_folder)

    @staticmethod
    def _predictions_file(folder):
        return os.path.join(folder, os.path.basename(folder) + '_predictions.csv') if folder else None

    def handle(self, result, recording_folder):
        if 'error' in result:
            return self.say(f'Classifier: {result["error"]}', error=True)
        self.latest = result
        self.counts[result['label']] += 1
        self._show()
        if self.predictions_path is None and recording_folder:     # recording started during the run
            self.predictions_path = self._predictions_file(recording_folder)
        if self.predictions_path:
            self._write(result)

    def _write(self, result):
        path = long_path(self.predictions_path)
        try:
            new = not os.path.exists(path)
            with open(path, 'a', newline='', encoding='utf-8') as f:
                if new:
                    f.write(','.join(self.PREDICTION_HEADER + [f'p_{c}' for c in result['classes']]) + '\n')
                f.write(','.join([str(result['cycle']), f'{result["start_s"]:.5f}', f'{result["period_s"]:.5f}',
                                  str(result['samples']), result['label'], f'{result["confidence"]:.4f}'] +
                                 [f'{result["probabilities"][c]:.4f}' for c in result['classes']]) + '\n')
        except OSError as error:
            self.say(f'Could not write predictions: {error}', error=True)
            self.predictions_path = None

    def _color(self, name):
        model = self.classifier.model
        classes = model.classes if model else []
        return TRIAL_COLORS[classes.index(name) % len(TRIAL_COLORS)] if name in classes else TEXT

    def _show(self):
        r = self.latest
        if r is None:
            self.result_label.setText('—')
            self.result_label.setStyleSheet(f'font-size: 20pt; font-weight: 700; color: {DIM};')
            self.detail_label.setText('waiting for the first full cycle' if self.active else '')
        else:
            self.result_label.setText(r['label'])
            self.result_label.setStyleSheet(f'font-size: 20pt; font-weight: 700; color: {self._color(r["label"])};')
            self.detail_label.setText(f'{r["confidence"] * 100:.0f} %   ·   cycle {r["cycle"]}\n'
                                      f'{r["period_s"]:.3f} s   ·   {r["compute_ms"]:.0f} ms')
        model = self.classifier.model
        total = sum(self.counts.values())
        if not model or not total:
            self.counts_label.setText('')
            return
        parts = [f'<span style="color:{self._color(c)}">●</span> {c} <b>{self.counts[c]}</b> '
                 f'({self.counts[c] / total * 100:.0f} %)' for c in model.classes]
        top, n = self.counts.most_common(1)[0]
        self.counts_label.setText(f'This run: {" &nbsp; ".join(parts)}<br>Majority: '
                                  f'<b style="color:{self._color(top)}">{top}</b> ({n}/{total} cycles)')

    def pill(self):
        """(color, text) for the header, or None when the classifier is off."""
        if not self.active:
            return None
        r = self.latest
        if r is None:
            return DIM, 'Classifier ready'
        return self._color(r['label']), f'{r["label"]} {r["confidence"] * 100:.0f} % · cycle {r["cycle"]}'

    # ---- settings
    def settings(self):
        return dict(classifier_model=self.model_path, classifier_enabled=self.enable_check.isChecked())

    def restore(self, s):
        path = s.get('classifier_model')
        if path and os.path.exists(path) and self.load(path, quiet=True):
            self.enable_check.setChecked(bool(s.get('classifier_enabled', True)))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, controller, state, recorder, config, config_path=None):
        super().__init__()
        self.controller, self.state, self.recorder = controller, state, recorder
        self.config, self.config_path = config, config_path
        self.connecting = False
        self.last_auto_name = None
        self.rate_counter = (time.monotonic(), 0)
        self.loop_rate = 0.0
        self.plot_window = 5
        self.classifier = ClassifierCard(state.classifier, self._say)

        self.setWindowTitle('OmniFish Tail')
        self.resize(1360, 860)

        root = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 10)
        outer.setSpacing(12)
        outer.addLayout(self._build_header())

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.setHandleWidth(10)
        split.addWidget(self._build_left_panel())
        split.addWidget(self._build_plots())
        split.setStretchFactor(1, 1)
        split.setSizes([390, 950])
        live = QtWidgets.QWidget()
        live_layout = QtWidgets.QVBoxLayout(live)
        live_layout.setContentsMargins(0, 8, 0, 0)
        live_layout.addWidget(split)

        self.message = label('', 'hint')
        self.compare = ComparePage(lambda: self.folder_edit.text(), self._say)
        self.tabs = QtWidgets.QTabWidget()
        tab_font = self.tabs.tabBar().font()   # set in code (not QSS) so the tab width fits the bold text
        tab_font.setPointSizeF(10.5)
        tab_font.setWeight(QtGui.QFont.DemiBold)
        self.tabs.tabBar().setFont(tab_font)
        self.tabs.tabBar().setElideMode(QtCore.Qt.ElideNone)
        self.tabs.addTab(live, 'Live control')
        self.tabs.addTab(self.compare, 'Compare recordings')
        outer.addWidget(self.tabs, 1)
        outer.addWidget(self.message)
        self.setCentralWidget(root)

        self._set_mode('sine')
        self._set_run_mode('duration')
        self._set_control('position')
        self._apply_config(self.config)            # config/tail.yaml ...
        self._auto_name()
        if not self._restore_settings():           # ... then the last session's settings, if any
            self._say(f'Settings from {self.config_path or "the built-in defaults"}')
        self.refresh_ports(select=self._saved_port)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        QtCore.QTimer.singleShot(300, self.connect_clicked)   # try the saved / auto-detected port at once

    # ------------------------------------------------------------ layout
    def _build_header(self):
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('OmniFish Tail', 'appTitle'))
        row.addSpacing(24)
        row.addWidget(label('Port', 'muted'))
        self.port_combo = QtWidgets.QComboBox()
        self.port_combo.setMinimumWidth(240)
        self.port_combo.setEditable(True)               # a port that is not listed can be typed in
        self.port_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.port_combo.setToolTip('Serial port of the U2D2. Auto = the first FTDI adapter found')
        row.addWidget(self.port_combo)
        refresh = QtWidgets.QPushButton('⟳')
        refresh.setObjectName('icon')
        refresh.setToolTip('Look for serial ports again')
        refresh.clicked.connect(lambda: self.refresh_ports(select=self._port()))
        row.addWidget(refresh)
        self.connect_button = QtWidgets.QPushButton('Connect')
        self.connect_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.connect_button.clicked.connect(self._connect_toggle)
        row.addWidget(self.connect_button)
        row.addStretch()
        self.conn_pill = label('', 'pill')
        self.run_pill = label('', 'pill')
        self.rec_pill = label('', 'pill')
        self.class_pill = label('', 'pill')
        self.class_pill.setToolTip('Latest cycle classification')
        for pill in (self.class_pill, self.conn_pill, self.run_pill, self.rec_pill):
            pill.setTextFormat(QtCore.Qt.RichText)
            row.addWidget(pill)
        return row

    def _build_left_panel(self):
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(12)
        layout.addWidget(self._build_motion_card())
        layout.addWidget(self._build_recording_card())
        layout.addWidget(self.classifier.frame)
        layout.addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(340)
        return scroll

    def _build_motion_card(self):
        frame, layout = card('Motion')

        # mode switch
        modes = QtWidgets.QHBoxLayout()
        modes.setSpacing(6)
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_buttons = {}
        for mode, text in (('sine', 'Sine wave'), ('cpg', 'CPG')):
            button = QtWidgets.QPushButton(text)
            button.setObjectName('seg')
            button.setCheckable(True)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda _, m=mode: self._set_mode(m))
            self.mode_group.addButton(button)
            self.mode_buttons[mode] = button
            modes.addWidget(button)
        layout.addLayout(modes)

        # shared
        self.center = ParamSlider('Center angle', '°', 0.0, 200.0, 0.5, 87.0, 1)
        self.amplitude = ParamSlider('Amplitude', '°', 0.0, 90.0, 0.5, 30.0, 1)
        layout.addWidget(self.center)
        layout.addWidget(self.amplitude)

        # sine only
        self.sine_box = clear(QtWidgets.QWidget())
        sine_layout = QtWidgets.QVBoxLayout(self.sine_box)
        sine_layout.setContentsMargins(0, 0, 0, 0)
        self.frequency = ParamSlider('Frequency', 'Hz', 0.01, 3.0, 0.01, 0.1, 2)
        sine_layout.addWidget(self.frequency)
        layout.addWidget(self.sine_box)

        # cpg only
        self.cpg_box = clear(QtWidgets.QWidget())
        cpg_layout = QtWidgets.QVBoxLayout(self.cpg_box)
        cpg_layout.setContentsMargins(0, 0, 0, 0)
        cpg_layout.setSpacing(8)
        self.cpg_frequency = ParamSlider('Frequency', 'Hz', 0.1, 3.0, 0.01, 0.8, 2)
        cpg_layout.addWidget(self.cpg_frequency)
        self.cpg_alpha = spin_box(1.0, 2.0, 0.01, 1.1, 2)
        self.cpg_rate = spin_box(5.0, 500.0, 1.0, 50.0, 0, ' Hz')
        for text, widget in (('CPG alpha', self.cpg_alpha), ('CPG step rate', self.cpg_rate)):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(label(text))
            row.addStretch()
            row.addWidget(widget)
            cpg_layout.addLayout(row)
        self.cpg_hint = label('', 'hint')
        self.cpg_hint.setWordWrap(True)
        cpg_layout.addWidget(self.cpg_hint)
        layout.addWidget(self.cpg_box)

        # run length: a fixed time, or a number of complete cycles (same count at any frequency)
        run_row = QtWidgets.QHBoxLayout()
        run_row.setSpacing(6)
        run_row.addWidget(label('Run length'))
        run_row.addStretch()
        self.run_group = QtWidgets.QButtonGroup(self)
        self.run_buttons = {}
        for key, text, tip in (('duration', 'Duration', 'Run for a fixed time'),
                               ('cycles', 'Cycles', 'Run until this many complete tail-beat cycles are '
                                                    'recorded (plus the warm-up before the first one)')):
            button = QtWidgets.QPushButton(text)
            button.setObjectName('seg')
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda _, k=key: self._set_run_mode(k))
            self.run_group.addButton(button)
            self.run_buttons[key] = button
            run_row.addWidget(button)
        layout.addLayout(run_row)
        self.duration = ParamSlider('Duration', 's', 1.0, 300.0, 1.0, 15.0, 0)
        self.n_cycles = ParamSlider('Number of cycles', '', 1.0, 200.0, 1.0, 20.0, 0)
        self.run_hint = label('', 'hint')
        layout.addWidget(self.duration)
        layout.addWidget(self.n_cycles)
        layout.addWidget(self.run_hint)

        # control: the Dynamixel's PD position loop, or the adaptive impedance (muscle) model
        control_row = QtWidgets.QHBoxLayout()
        control_row.setSpacing(6)
        control_row.addWidget(label('Control'))
        control_row.addStretch()
        self.control_group = QtWidgets.QButtonGroup(self)
        self.control_buttons = {}
        for key, text, tip in (('position', 'Position', "The Dynamixel's own PD loop follows the wave"),
                               ('muscle', 'Muscle model',
                                'Adaptive impedance: K, D, F adapt to the tracking error every step and the '
                                'torque is sent as goal current (motor in current mode during the run)')):
            button = QtWidgets.QPushButton(text)
            button.setObjectName('seg')
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda _, k=key: self._set_control(k))
            self.control_group.addButton(button)
            self.control_buttons[key] = button
            control_row.addWidget(button)
        layout.addLayout(control_row)
        self.muscle_box = clear(QtWidgets.QWidget())
        muscle_layout = QtWidgets.QVBoxLayout(self.muscle_box)
        muscle_layout.setContentsMargins(0, 0, 0, 0)
        muscle_layout.setSpacing(8)
        self.muscle_a = ParamSlider('a · compliance', '', 0.01, 5.0, 0.01, 1.0, 2)
        self.muscle_b = ParamSlider('b · error sensitivity', '', 0.0, 100.0, 0.5, 20.0, 1)
        self.muscle_beta = ParamSlider('β · velocity-error weight', '', 0.0, 1.0, 0.01, 0.0, 2)
        self.muscle_a.setToolTip('Base compliance of the muscle model: smaller a = stiffer tail')
        self.muscle_b.setToolTip('How strongly the stiffness reacts to the tracking error')
        self.muscle_beta.setToolTip('Weight of the velocity error in the tracking error (0 = position only)')
        for widget in (self.muscle_a, self.muscle_b, self.muscle_beta):
            muscle_layout.addWidget(widget)
        muscle_hint = label('τ = −F − K·e − D·ė; K, D, F adapt every step.\n'
                            'Current and safety limits: see Advanced.', 'hint')
        muscle_layout.addWidget(muscle_hint)
        layout.addWidget(self.muscle_box)

        # advanced
        self.advanced_toggle = QtWidgets.QPushButton('▸  Advanced')
        self.advanced_toggle.setObjectName('link')
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setCursor(QtCore.Qt.PointingHandCursor)
        layout.addWidget(self.advanced_toggle)
        self.advanced_box = clear(QtWidgets.QWidget())
        adv = QtWidgets.QGridLayout(self.advanced_box)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setVerticalSpacing(6)
        self.control_rate = spin_box(10.0, 2000.0, 10.0, 100.0, 0, ' Hz')
        self.torque_constant = spin_box(0.1, 10.0, 0.01, 1.78, 2, ' Nm/A')
        self.torque_constant.setToolTip('Motor torque per amp, used to turn the muscle torque into goal current.\n'
                                        '1.78 ≈ XM430-W350 at 12 V (stall torque / stall current) - '
                                        'set it for your motor')
        self.max_current = spin_box(10.0, 6000.0, 10.0, 1000.0, 0, ' mA')
        self.max_current.setToolTip('Muscle control never sends more goal current than this')
        self.safety_margin = spin_box(1.0, 90.0, 1.0, 30.0, 0, ' °')
        self.safety_margin.setToolTip('A muscle run stops if the tail goes further than amplitude + this from center')
        for row, (text, widget) in enumerate((('Control loop rate', self.control_rate),
                                              ('Torque constant (muscle)', self.torque_constant),
                                              ('Max goal current (muscle)', self.max_current),
                                              ('Safety margin (muscle)', self.safety_margin))):
            adv.addWidget(label(text), row, 0)
            adv.addWidget(widget, row, 1, QtCore.Qt.AlignRight)
        self.advanced_box.setVisible(False)
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        layout.addWidget(self.advanced_box)

        # actions
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        self.start_button = QtWidgets.QPushButton('▶   Start run')
        self.start_button.setObjectName('primary')
        self.stop_button = QtWidgets.QPushButton('■   Stop')
        self.stop_button.setObjectName('stop')
        for button in (self.start_button, self.stop_button):
            button.setCursor(QtCore.Qt.PointingHandCursor)
        self.start_button.clicked.connect(self.start_clicked)
        self.stop_button.clicked.connect(self.stop_clicked)
        buttons.addWidget(self.start_button, 2)
        buttons.addWidget(self.stop_button, 1)
        layout.addSpacing(4)
        layout.addLayout(buttons)
        reset = QtWidgets.QPushButton('Reset to config file')
        reset.setObjectName('link')
        reset.setCursor(QtCore.Qt.PointingHandCursor)
        reset.setToolTip(f'Replace these settings with the ones in {self.config_path or "the built-in defaults"}')
        reset.clicked.connect(self._reset_to_config)
        links = QtWidgets.QHBoxLayout()
        links.addStretch()
        links.addWidget(reset)
        links.addStretch()
        layout.addLayout(links)

        for widget in (self.center, self.amplitude, self.frequency, self.cpg_frequency, self.duration,
                       self.n_cycles, self.muscle_a, self.muscle_b, self.muscle_beta):
            widget.valueChanged.connect(self._settings_changed)
        for widget in (self.cpg_alpha, self.cpg_rate):
            widget.valueChanged.connect(self._settings_changed)
        return frame

    def _build_recording_card(self):
        frame, layout = card('Recording')

        layout.addWidget(label('File name', 'muted'))
        name_row = QtWidgets.QHBoxLayout()
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setPlaceholderText('file name')
        auto = QtWidgets.QPushButton('Auto')
        auto.setToolTip('Build the name from label + settings')
        auto.clicked.connect(self._auto_name)
        name_row.addWidget(self.name_edit, 1)
        name_row.addWidget(auto)
        layout.addLayout(name_row)
        self.name_preview = label('', 'hint')
        self.name_preview.setToolTip('Date and time (ddmmyyyy_hhmmss) are added when the recording starts')
        # long names must not widen the panel: shorten with … instead (full name in the tooltip)
        self.name_preview.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout.addWidget(self.name_preview)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.addWidget(label('Label', 'muted'), 0, 0)
        grid.addWidget(label('Folder', 'muted'), 0, 1)
        self.label_edit = QtWidgets.QLineEdit('air')
        self.label_edit.setFixedWidth(90)
        self.label_edit.textChanged.connect(self._follow_auto_name)
        self.folder_edit = QtWidgets.QLineEdit(DEFAULT_RECORDING_DIR)
        self.folder_edit.setToolTip(self.folder_edit.text())
        self.folder_edit.textChanged.connect(self.folder_edit.setToolTip)
        browse = QtWidgets.QPushButton('…')
        browse.setObjectName('icon')
        browse.setToolTip('Choose folder')
        browse.clicked.connect(self._browse)
        folder_row = QtWidgets.QHBoxLayout()
        folder_row.setSpacing(6)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        grid.addWidget(self.label_edit, 1, 0)
        grid.addLayout(folder_row, 1, 1)
        layout.addLayout(grid)

        self.auto_record_check = QtWidgets.QCheckBox('Record each run automatically')
        self.auto_record_check.setToolTip('Start run opens a new file; it closes when the run ends')
        self.auto_record_check.setChecked(True)
        self.cycles_check = QtWidgets.QCheckBox('Also save cycles (one JSON file)')
        self.cycles_check.setToolTip('When a recording ends, cut it into tail-beat cycles and write them all to '
                                     '<recording>/<name>_cycles.json (points per cycle: see the Compare tab)')
        self.cycles_check.setChecked(True)
        layout.addWidget(self.cycles_check)
        layout.addWidget(self.auto_record_check)

        self.record_button = QtWidgets.QPushButton('●   Record')
        self.record_button.setObjectName('record')
        self.record_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.record_button.clicked.connect(self.record_clicked)
        layout.addWidget(self.record_button)
        return frame

    def _build_plots(self):
        frame, layout = card()
        layout.setSpacing(10)

        toolbar = QtWidgets.QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(label('LIVE', 'cardTitle'))
        toolbar.addSpacing(16)
        toolbar.addWidget(label('Window', 'muted'))
        self.window_group = QtWidgets.QButtonGroup(self)
        for seconds in PLOT_WINDOWS_S:
            button = QtWidgets.QPushButton(f'{seconds} s')
            button.setObjectName('seg')
            button.setCheckable(True)
            button.setChecked(seconds == self.plot_window)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda _, s=seconds: setattr(self, 'plot_window', s))
            self.window_group.addButton(button)
            toolbar.addWidget(button)
        toolbar.addStretch()
        toolbar.addWidget(label('Show', 'muted'))

        pg.setConfigOptions(antialias=True, background=CARD, foreground=MUTED)
        self.plots_split = clear(QtWidgets.QSplitter(QtCore.Qt.Vertical))
        self.plots_split.setHandleWidth(8)
        self.angle_plot = self._make_plot('Angle (°)')
        self.velocity_plot = self._make_plot('Velocity (rpm)')
        self.current_plot = self._make_plot('Current (mA)')
        self.current_plot.setLabel('bottom', 'time (s)')
        self.velocity_plot.setXLink(self.angle_plot)
        self.current_plot.setXLink(self.angle_plot)
        legend = self.angle_plot.addLegend(offset=(-10, 6), labelTextColor=MUTED)
        legend.setBrush(pg.mkBrush(CARD))
        self.target_curve = self.angle_plot.plot(name='target', pen=pg.mkPen(ACCENT, width=2, style=QtCore.Qt.DashLine))
        self.actual_curve = self.angle_plot.plot(name='actual', pen=pg.mkPen(ORANGE, width=2))
        self.velocity_curve = self.velocity_plot.plot(pen=pg.mkPen(PURPLE, width=2))
        self.current_curve = self.current_plot.plot(pen=pg.mkPen(CYAN, width=2))

        # impedance (muscle model): K and D share a plot, tau and F share another
        self.impedance_plot = self._make_plot('K (Nm/rad) · D (Nm·s/rad)')
        self.torque_plot = self._make_plot('Torque (Nm)')
        self.impedance_plot.setXLink(self.angle_plot)
        self.torque_plot.setXLink(self.angle_plot)
        for plot in (self.impedance_plot, self.torque_plot):
            plot_legend = plot.addLegend(offset=(-10, 6), labelTextColor=MUTED)
            plot_legend.setBrush(pg.mkBrush(CARD))
        self.k_curve = self.impedance_plot.plot(name='K', pen=pg.mkPen(K_COLOR, width=2))
        self.d_curve = self.impedance_plot.plot(name='D', pen=pg.mkPen(D_COLOR, width=2))
        self.tau_curve = self.torque_plot.plot(name='τ cmd', pen=pg.mkPen(RED, width=2))
        self.f_curve = self.torque_plot.plot(name='F', pen=pg.mkPen(F_COLOR, width=1.5, style=QtCore.Qt.DashLine))

        self.plot_chips = {}
        for name, plot, shown in (('Angle', self.angle_plot, True), ('Velocity', self.velocity_plot, True),
                                  ('Current', self.current_plot, True), ('K / D', self.impedance_plot, False),
                                  ('Torque', self.torque_plot, False)):
            self.plots_split.addWidget(plot)
            chip = QtWidgets.QPushButton(name)
            chip.setObjectName('chip')
            chip.setCheckable(True)
            chip.setCursor(QtCore.Qt.PointingHandCursor)
            chip.toggled.connect(plot.setVisible)
            chip.setChecked(shown)
            plot.setVisible(shown)
            self.plot_chips[name] = chip
            toolbar.addWidget(chip)
        self.plots_split.setSizes([400, 220, 220, 220, 220])
        layout.addLayout(toolbar)
        layout.addWidget(self.plots_split, 1)

        tiles = QtWidgets.QHBoxLayout()
        tiles.setSpacing(10)
        self.tiles = {}
        for key, title, color in (('actual', 'Actual angle', ORANGE), ('target', 'Target angle', ACCENT),
                                  ('velocity', 'Velocity', PURPLE), ('current', 'Current', CYAN),
                                  ('k', 'K (Nm/rad)', K_COLOR), ('d', 'D (Nm·s/rad)', D_COLOR),
                                  ('tau', 'τ cmd (Nm)', RED), ('rate', 'Loop rate', GREEN)):
            self.tiles[key] = Tile(title, color)
            tiles.addWidget(self.tiles[key])
        layout.addLayout(tiles)
        return frame

    def _make_plot(self, title):
        plot = pg.PlotWidget()
        plot.setMinimumHeight(90)
        plot.showGrid(x=True, y=True, alpha=0.25)
        plot.setLabel('left', title)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(x=False, y=False)
        plot.getPlotItem().setClipToView(True)
        plot.getPlotItem().setDownsampling(auto=True, mode='peak')
        plot.enableAutoRange(axis='y')
        plot.getAxis('left').setWidth(58)
        for axis in ('left', 'bottom'):
            plot.getAxis(axis).setPen(pg.mkPen(BORDER))
            plot.getAxis(axis).setTextPen(pg.mkPen(MUTED))
        return plot

    # ------------------------------------------------------------ settings
    def _mode(self):
        return 'cpg' if self.mode_buttons['cpg'].isChecked() else 'sine'

    def _set_mode(self, mode):
        self.mode_buttons[mode].setChecked(True)
        self.sine_box.setVisible(mode == 'sine')
        self.cpg_box.setVisible(mode == 'cpg')
        self._settings_changed()

    def _control(self):
        return 'muscle' if self.control_buttons['muscle'].isChecked() else 'position'

    def _set_control(self, control):
        control = control if control in self.control_buttons else 'position'
        was_muscle = self._control() == 'muscle' and self.control_buttons['muscle'].isChecked()
        self.control_buttons[control].setChecked(True)
        muscle = control == 'muscle'
        self.muscle_box.setVisible(muscle)
        for key in ('k', 'd', 'tau'):
            self.tiles[key].setVisible(muscle)
        if muscle and not was_muscle:          # show the impedance plots when muscle control is picked
            self.plot_chips['K / D'].setChecked(True)
            self.plot_chips['Torque'].setChecked(True)
        self._settings_changed()

    def _run_mode(self):
        return 'cycles' if self.run_buttons['cycles'].isChecked() else 'duration'

    def _set_run_mode(self, run_mode):
        run_mode = run_mode if run_mode in self.run_buttons else 'duration'
        self.run_buttons[run_mode].setChecked(True)
        self.duration.setVisible(run_mode == 'duration')
        self.n_cycles.setVisible(run_mode == 'cycles')
        self._settings_changed()

    def _frequency_hz(self):
        return self.frequency.value() if self._mode() == 'sine' else self.cpg_frequency.value()

    def _expected_run_s(self):
        """Expected run time: cycles mode = warm-up (≈1 cycle) + n cycles."""
        if self._run_mode() == 'duration':
            return self.duration.value()
        return (self.n_cycles.value() + 1) / max(self._frequency_hz(), 1e-6)

    def _toggle_advanced(self, shown):
        self.advanced_box.setVisible(shown)
        self.advanced_toggle.setText(('▾' if shown else '▸') + '  Advanced')

    def _cpg_phi(self):
        return 2.0 * math.pi * self.cpg_frequency.value() / self.cpg_rate.value()

    def _settings_changed(self, *_):
        phi = self._cpg_phi()
        ok = self.cpg_alpha.value() * math.cos(phi) > 1.0
        self.cpg_hint.setText(f'φ = {phi:.4f} rad/step' + ('' if ok else
                              '\nToo fast: needs alpha·cos φ > 1.\nRaise alpha or the step rate.'))
        self.cpg_hint.setStyleSheet('' if ok else f'color: {RED};')
        if hasattr(self, 'run_hint'):
            freq = self._frequency_hz()
            if self._run_mode() == 'cycles':
                self.run_hint.setText(f'≈ {self._expected_run_s():.1f} s at {freq:g} Hz\n'
                                      f'(1 warm-up + {self.n_cycles.value():g} recorded cycles)')
            else:
                self.run_hint.setText(f'≈ {max(self.duration.value() * freq - 1, 0):.0f} complete cycles '
                                      f'at {freq:g} Hz')
        self._follow_auto_name()

    def _collect(self):
        values = dict(MOTION_DEFAULTS)
        values.update(mode=self._mode(), center_angle=self.center.value(),
                      amplitude_deg=self.amplitude.value(), run_mode=self._run_mode(),
                      duration_s=self.duration.value(), n_cycles=int(self.n_cycles.value()),
                      control_rate_hz=self.control_rate.value(), control=self._control(),
                      muscle_a=self.muscle_a.value(), muscle_b=self.muscle_b.value(),
                      muscle_beta=self.muscle_beta.value(),
                      torque_constant_nm_per_a=self.torque_constant.value(),
                      max_current_ma=self.max_current.value(), safety_margin_deg=self.safety_margin.value())
        if values['mode'] == 'sine':
            values['frequency_hz'] = self.frequency.value()
        else:
            values.update(cpg_phi=self._cpg_phi(), cpg_alpha=self.cpg_alpha.value(),
                          cpg_rate_hz=self.cpg_rate.value())
        return values

    def _apply_config(self, values):
        """Put settings (config file names, see config.py) into the widgets."""
        if values.get('run_mode') in ('duration', 'cycles'):
            self._set_run_mode(values['run_mode'])
        if values.get('control') in ('position', 'muscle'):
            self._set_control(values['control'])
        for key, widget in (('center_angle', self.center), ('amplitude_deg', self.amplitude),
                            ('frequency_hz', self.frequency), ('duration_s', self.duration),
                            ('n_cycles', self.n_cycles), ('muscle_a', self.muscle_a),
                            ('muscle_b', self.muscle_b), ('muscle_beta', self.muscle_beta)):
            if values.get(key) is not None:
                widget.set_value(float(values[key]))
        for key, widget in (('torque_constant_nm_per_a', self.torque_constant),
                            ('max_current_ma', self.max_current), ('safety_margin_deg', self.safety_margin),
                            ('cpg_alpha', self.cpg_alpha), ('cpg_rate_hz', self.cpg_rate),
                            ('control_rate_hz', self.control_rate)):
            if values.get(key) is not None:
                widget.setValue(float(values[key]))
        if values.get('cpg_phi') is not None:
            self.cpg_frequency.set_value(float(values['cpg_phi']) * self.cpg_rate.value() / (2 * math.pi))
        if values.get('mode') in ('sine', 'cpg'):
            self._set_mode(values['mode'])

    def _reset_to_config(self):
        try:
            self.config = load_config(self.config_path)
        except Exception as error:
            return self._say(f'Could not read the config file: {error}', error=True)
        self._apply_config(self.config)
        self._auto_name()
        self.save_settings()
        self._say(f'Settings reset to {self.config_path or "the built-in defaults"}')

    # ------------------------------------------------------------ remembered settings
    def _settings(self):
        name = self.name_edit.text().strip()
        return dict(
            version=1, mode=self._mode(),
            center_angle=self.center.value(), amplitude_deg=self.amplitude.value(),
            frequency_hz=self.frequency.value(), cpg_frequency_hz=self.cpg_frequency.value(),
            cpg_alpha=self.cpg_alpha.value(), cpg_rate_hz=self.cpg_rate.value(),
            run_mode=self._run_mode(), duration_s=self.duration.value(), n_cycles=int(self.n_cycles.value()),
            control_rate_hz=self.control_rate.value(),
            control=self._control(), muscle_a=self.muscle_a.value(), muscle_b=self.muscle_b.value(),
            muscle_beta=self.muscle_beta.value(), torque_constant_nm_per_a=self.torque_constant.value(),
            max_current_ma=self.max_current.value(), safety_margin_deg=self.safety_margin.value(),
            plot_chips={name: chip.isChecked() for name, chip in self.plot_chips.items()},
            port=self._port(),
            label=self.label_edit.text(), folder=self.folder_edit.text(),
            name=name, name_is_auto=(name == self.last_auto_name),
            auto_record=self.auto_record_check.isChecked(),
            save_cycles=self.cycles_check.isChecked(), cycle_points=self.compare.points_spin.value(),
            compare_view=self.compare.view, compare_sensor=self.compare.sensor,
            plot_window=self.plot_window, advanced_open=self.advanced_toggle.isChecked(),
            tab=self.tabs.currentIndex(),
            **self.classifier.settings(),
            geometry=bytes(self.saveGeometry().toBase64()).decode())

    def save_settings(self):
        try:
            os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
            tmp = SETTINGS_PATH + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self._settings(), f, indent=2)
            replace_file(tmp, SETTINGS_PATH)    # never leave a half-written file
        except OSError as error:
            self._say(f'Could not save settings: {error}', error=True)

    def _restore_settings(self):
        self._saved_port = self.config.get('device', 'auto')
        try:
            with open(SETTINGS_PATH, encoding='utf-8') as f:
                s = json.load(f)
        except (OSError, ValueError):
            return False
        self._saved_port = s.get('port') or self._saved_port
        try:
            for key, widget in (('center_angle', self.center), ('amplitude_deg', self.amplitude),
                                ('frequency_hz', self.frequency), ('cpg_frequency_hz', self.cpg_frequency),
                                ('duration_s', self.duration), ('n_cycles', self.n_cycles),
                                ('muscle_a', self.muscle_a), ('muscle_b', self.muscle_b),
                                ('muscle_beta', self.muscle_beta)):
                if key in s:
                    widget.set_value(float(s[key]))
            self._set_run_mode(s.get('run_mode', 'duration'))
            self._set_control(s.get('control', 'position'))
            for key, widget in (('cpg_alpha', self.cpg_alpha), ('cpg_rate_hz', self.cpg_rate),
                                ('control_rate_hz', self.control_rate),
                                ('torque_constant_nm_per_a', self.torque_constant),
                                ('max_current_ma', self.max_current), ('safety_margin_deg', self.safety_margin)):
                if key in s:
                    widget.setValue(float(s[key]))
            for name, shown in s.get('plot_chips', {}).items():
                if name in self.plot_chips:
                    self.plot_chips[name].setChecked(bool(shown))
            if s.get('mode') in ('sine', 'cpg'):
                self._set_mode(s['mode'])
            self.label_edit.setText(s.get('label', self.label_edit.text()))
            folder = s.get('folder') or self.folder_edit.text()
            if not os.path.isdir(folder) and not os.path.isdir(os.path.dirname(folder) or '.'):
                folder = DEFAULT_RECORDING_DIR     # e.g. a Linux path in settings copied to Windows
            self.folder_edit.setText(folder)
            self.auto_record_check.setChecked(bool(s.get('auto_record', True)))
            self.cycles_check.setChecked(bool(s.get('save_cycles', True)))
            self.compare.points_spin.setValue(int(s.get('cycle_points', 100)))
            self.compare.set_view(s.get('compare_view', 'time'))
            if s.get('compare_sensor') in [key for key, *_ in SENSORS]:
                self.compare._set_sensor(s['compare_sensor'])
            if s.get('name_is_auto', True) or not s.get('name'):
                self._auto_name()
            else:
                self.name_edit.setText(s['name'])
            if s.get('plot_window') in PLOT_WINDOWS_S:
                self.plot_window = s['plot_window']
                self.window_group.buttons()[PLOT_WINDOWS_S.index(self.plot_window)].setChecked(True)
            self.advanced_toggle.setChecked(bool(s.get('advanced_open', False)))
            if s.get('tab') in (0, 1):
                self.tabs.setCurrentIndex(s['tab'])
            self.classifier.restore(s)
            if s.get('geometry'):
                self.restoreGeometry(QtCore.QByteArray.fromBase64(s['geometry'].encode()))
        except (TypeError, ValueError, KeyError):
            return False
        self._say(f'Restored your last settings ({SETTINGS_PATH})')
        return True

    # ------------------------------------------------------------ file name
    def _auto_name(self):
        mode = self._mode()
        freq = self.frequency.value() if mode == 'sine' else self.cpg_frequency.value()
        label_text = self.label_edit.text().strip() or 'run'
        cycles = f'_n{self.n_cycles.value():g}' if self._run_mode() == 'cycles' else ''
        muscle = ''
        if self._control() == 'muscle':
            muscle = f'_mus_a{self.muscle_a.value():g}_b{self.muscle_b.value():g}'
            if self.muscle_beta.value():
                muscle += f'_beta{self.muscle_beta.value():g}'
        self.last_auto_name = (f'{label_text}_{mode}_amp{self.amplitude.value():g}'
                               f'_c{self.center.value():g}_f{freq:g}{cycles}{muscle}')
        self.name_edit.setText(self.last_auto_name)

    def _follow_auto_name(self, *_):
        """Keep the name in sync with the settings until the user types their own."""
        if hasattr(self, 'name_edit') and self.name_edit.text() == self.last_auto_name:
            self._auto_name()

    def _browse(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Recording folder', self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)

    # ------------------------------------------------------------ actions
    def _say(self, text, error=False):
        self.message.setText(text)
        self.message.setStyleSheet(f'color: {RED};' if error else '')

    def _in_background(self, job, on_done):
        """Run job() in a worker thread; on_done(result, error) runs later in the Qt thread."""
        def worker():
            try:
                result, error = job(), None
            except Exception as exc:
                result, error = None, exc
            self.state.events.put(('done', on_done, result, error))
        threading.Thread(target=worker, daemon=True).start()

    # ---- serial port / connection
    def _port(self):
        """The chosen port: a listed one, or whatever was typed (e.g. COM12)."""
        text = self.port_combo.currentText().strip()
        index = self.port_combo.currentIndex()
        if index >= 0 and text == self.port_combo.itemText(index):
            return self.port_combo.itemData(index) or 'auto'
        return text.split(' ')[0] if text else 'auto'

    def refresh_ports(self, select=None):
        try:
            ports = list_serial_ports()
        except Exception:
            ports = []
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItem('Auto (U2D2)', 'auto')
        for device, description in ports:
            self.port_combo.addItem(f'{device} · {description}' if description != device else device, device)
        if select and select != 'auto' and self.port_combo.findData(select) < 0:
            self.port_combo.addItem(f'{select} (not found)', select)
        index = self.port_combo.findData(select or 'auto')
        self.port_combo.setCurrentIndex(max(index, 0))
        self.port_combo.blockSignals(False)

    def _connect_toggle(self):
        if self.controller.connected:
            self.controller.disconnect()
            self._say('Disconnected (motor torque off)')
        else:
            self.connect_clicked()

    def connect_clicked(self):
        if self.connecting or self.controller.connected:
            return
        self.connecting = True
        port = self._port()
        motor_cfg = {k: self.config.get(k, v) for k, v in MOTOR_DEFAULTS.items()}
        center = self.center.value()
        self._say(f'Connecting to {port}…')

        def done(message, error):
            self.connecting = False
            if error:
                return self._say(f'Could not connect: {error}', error=True)
            self._say(message)
            self.refresh_ports(select=self.controller.device)
            self.save_settings()
        self._in_background(lambda: self.controller.connect(port, motor_cfg, center), done)

    # ---- runs
    def start_clicked(self):
        self.save_settings()
        values = self._collect()
        auto = self.auto_record_check.isChecked() and not self.recorder.active
        path = None
        self.state.classifier.set_wave(values['center_angle'], values['amplitude_deg'])
        try:
            if auto:
                path = self.recorder.start(self.folder_edit.text(), self.name_edit.text(), auto=True)
            message = self.controller.start(values)
        except Exception as error:
            if path:
                self.recorder.stop()
                _remove_empty_recording(path)
            return self._say(f'Could not start: {error}', error=True)
        self._say(message + (f'   ·   recording to {path}' if path else ''))

    def stop_clicked(self):
        self._say('Stopping…' if self.controller.stop() else 'No run in progress')

    def record_clicked(self):
        if self.recorder.active:
            return self._finish_recording()
        try:
            path = self.recorder.start(self.folder_edit.text(), self.name_edit.text())
            self._say(f'Recording to {path}')
        except Exception as error:
            self._say(f'Could not record: {error}', error=True)

    def _finish_recording(self):
        path, count = self.recorder.stop()
        if not path:
            return
        message = f'Saved {count} samples to {path}'
        if count:
            self.compare.add_paths([path], checked=False, quiet=True)   # ready to tick in Compare
            if self.cycles_check.isChecked():
                try:
                    cycles, files = self.compare.export_path(path)
                    message += f'  ·  {cycles} cycles → ' + ', '.join(os.path.basename(f) for f in files)
                except Exception as error:
                    print_log('error', f'cycle export of {path} failed:\n{traceback.format_exc()}')
                    return self._say(f'{message}  ·  cycle export FAILED: {error}', error=True)
        self._say(message)

    # ------------------------------------------------------------ periodic update
    def _tick(self):
        while True:
            try:
                event = self.state.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == 'running' and event[1]:
                self.classifier.start_run(self.recorder.path if self.recorder.active else None)
            elif event[0] == 'running' and not event[1] and self.recorder.active and self.recorder.auto:
                self._finish_recording()
            elif event[0] == 'classified':
                self.classifier.handle(event[1], self.recorder.path if self.recorder.active else None)
            elif event[0] == 'log' and event[1] != 'info':
                self._say(event[2], error=True)   # warnings and errors (run aborted, slow loop, ...)
            elif event[0] == 'log' and event[2].startswith('run finished'):
                self._say(event[2])
            elif event[0] == 'done':
                _, callback, result, error = event
                callback(result, error)

        connected = self.controller.connected
        self._refresh_status(connected)
        self._refresh_tiles()
        self._refresh_plots()

    @staticmethod
    def _pill(color, text):
        return f'<span style="color:{color}">●</span>&nbsp;&nbsp;{text}'

    def _refresh_status(self, connected):
        if connected:
            text = f'Motor {self.controller.motor.model_name} on {self.controller.device}'
        else:
            text = 'Connecting…' if self.connecting else 'Motor not connected'
        self.conn_pill.setText(self._pill(GREEN if connected else (ORANGE if self.connecting else RED), text))
        self.connect_button.setText('Disconnect' if connected else 'Connect')
        running = self.state.running
        self.connect_button.setEnabled(not self.connecting and not running)
        self.port_combo.setEnabled(not connected and not self.connecting)
        latest = self.state.latest
        if running and latest is not None:
            if self._run_mode() == 'cycles':
                text = (f'Running {latest.mode}{" · muscle" if latest.control == "muscle" else ""} · '
                        f'{self.n_cycles.value():g} cycles · '
                        f'{latest.t:4.1f} / ≈{self._expected_run_s():.0f} s')
            else:
                text = (f'Running {latest.mode}{" · muscle" if latest.control == "muscle" else ""} · '
                        f'{latest.t:4.1f} / {self.duration.value():g} s')
        else:
            text = 'Running' if running else 'Idle'
        self.run_pill.setText(self._pill(GREEN if running else DIM, text))
        self.start_button.setEnabled(connected and not running)
        self.stop_button.setEnabled(running)

        recording = self.recorder.active
        if recording:
            elapsed = time.monotonic() - self.recorder.started_at
            self.rec_pill.setText(self._pill(RED, f'REC {os.path.basename(self.recorder.path)} · '
                                                  f'{self.recorder.count} samples · {elapsed:.0f} s'))
        else:
            self.rec_pill.setText(self._pill(DIM, 'Not recording'))
        classified = self.classifier.pill()
        self.class_pill.setVisible(classified is not None)
        if classified:
            self.class_pill.setText(self._pill(*classified))
        name = self.name_edit.text().strip()
        full = f'Saved as  {stamped(name)}' if name else 'Enter a file name'
        width = max(self.name_preview.width(), 50)
        self.name_preview.setText(self.name_preview.fontMetrics().elidedText(full, QtCore.Qt.ElideMiddle, width))
        self.name_preview.setToolTip(full)
        if self.record_button.property('recording') != recording:
            self.record_button.setProperty('recording', recording)
            self.record_button.setText('■   Stop recording' if recording else '●   Record')
            self.record_button.style().unpolish(self.record_button)
            self.record_button.style().polish(self.record_button)

    def _refresh_tiles(self):
        now = time.monotonic()
        t_prev, n_prev = self.rate_counter
        if now - t_prev >= 1.0:
            self.loop_rate = (self.state.sample_count - n_prev) / (now - t_prev)
            self.rate_counter = (now, self.state.sample_count)
        self.tiles['rate'].set(f'{self.loop_rate:.0f} Hz')
        msg = self.state.latest
        if msg is None:
            return
        self.tiles['actual'].set(f'{msg.actual_angle_deg:.1f}°')
        self.tiles['target'].set(f'{msg.target_angle_deg:.1f}°')
        self.tiles['velocity'].set(f'{msg.velocity_raw * VELOCITY_RPM_PER_UNIT:.1f} rpm')
        self.tiles['current'].set(f'{msg.current_ma:.0f} mA')
        muscle = msg.control == 'muscle'
        self.tiles['k'].set(f'{msg.stiffness_k:.3g}' if muscle else '—')
        self.tiles['d'].set(f'{msg.damping_d:.3g}' if muscle else '—')
        self.tiles['tau'].set(f'{msg.torque_cmd_nm:+.2f}' if muscle else '—')

    def _refresh_plots(self):
        if self.tabs.currentIndex() != 0:   # live plots are hidden on the Compare tab
            return
        samples = list(self.state.samples)      # snapshot: the controller thread keeps appending
        window = self.plot_window
        if not samples:
            for curve in (self.target_curve, self.actual_curve, self.velocity_curve, self.current_curve,
                          self.k_curve, self.d_curve, self.tau_curve, self.f_curve):
                curve.setData([], [])
            self.angle_plot.setXRange(0, window, padding=0)
            return
        t_end = samples[-1][0]
        recent = []
        for sample in reversed(samples):
            if sample[0] < t_end - window or sample[0] > t_end:
                break
            recent.append(sample)
        data = np.array(recent[::-1])
        t = data[:, 0]
        self.target_curve.setData(t, data[:, 1])
        self.actual_curve.setData(t, data[:, 2])
        self.velocity_curve.setData(t, data[:, 3])
        self.current_curve.setData(t, data[:, 4])
        self.k_curve.setData(t, data[:, 5])
        self.d_curve.setData(t, data[:, 6])
        self.f_curve.setData(t, data[:, 7])
        self.tau_curve.setData(t, data[:, 8])
        start = max(0.0, t_end - window)
        self.angle_plot.setXRange(start, start + window, padding=0)

    def closeEvent(self, event):
        self.timer.stop()
        self.controller.stop(wait=True)        # the tail returns to the center first
        if self.recorder.active:
            self._finish_recording()
        self.save_settings()
        self.controller.close()
        self.state.classifier.close()
        event.accept()


def _light_palette():
    palette = QtGui.QPalette()
    for role, color in ((QtGui.QPalette.Window, BG), (QtGui.QPalette.WindowText, TEXT),
                        (QtGui.QPalette.Base, CARD), (QtGui.QPalette.AlternateBase, FIELD),
                        (QtGui.QPalette.Text, TEXT), (QtGui.QPalette.Button, CARD),
                        (QtGui.QPalette.ButtonText, TEXT), (QtGui.QPalette.Highlight, ACCENT),
                        (QtGui.QPalette.HighlightedText, '#ffffff'), (QtGui.QPalette.ToolTipBase, TEXT),
                        (QtGui.QPalette.ToolTipText, '#ffffff')):
        palette.setColor(role, QtGui.QColor(color))
    return palette


def _remove_empty_recording(path):
    """Delete a recording folder that only holds the CSV header (start failed)."""
    try:
        for name in os.listdir(path):
            os.remove(os.path.join(path, name))
        os.rmdir(path)
    except OSError:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description='OmniFish tail GUI')
    parser.add_argument('--config', help='settings file (default: config/tail.yaml)')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except Exception as error:
        sys.exit(f'Could not read the config file: {error}')

    recorder = Recorder()
    state = LiveState(recorder)
    controller = TailController(on_sample=state.on_sample, on_running=state.on_running, on_log=state.on_log)

    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    app.setPalette(_light_palette())
    app.setStyleSheet(STYLE)
    config_path = args.config or (DEFAULT_CONFIG if os.path.exists(DEFAULT_CONFIG) else None)
    window = MainWindow(controller, state, recorder, config, config_path)
    window.show()
    # Ctrl+C in the terminal closes the window cleanly (the tail returns to the center first)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: QtCore.QTimer.singleShot(0, window.close))
    try:
        app.exec_()
    finally:
        controller.close()
        recorder.stop()


if __name__ == '__main__':
    main()
