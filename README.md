# OmniFish tail controller (VISTEC)

Control, recording and data tools for the OmniFish robotic fish tail. The tail is driven by one Dynamixel X-series servo (Protocol 2.0, ID 1) through a U2D2 adapter.

This is the `windows` branch: plain Python with no ROS. The ROS 2 Humble version is on the `ros2` branch. It runs on Windows, and also on Linux and macOS.

- **Motion:** a sine wave or an SO(2) CPG around a center angle.
- **Run length:** a set duration, or a set number of complete tail-beat cycles (useful when collecting data at different frequencies).
- **Control:**
  - **Position:** the Dynamixel's own PD loop follows the commanded angle.
  - **Muscle model:** adaptive impedance control. Every step the PC computes stiffness K, damping D and feedforward F from the tracking error and sends the torque as goal current.
- **GUI:** connect to the motor, live control and plots, a record button, and a page for comparing trials.
- **Recording:** every control-loop sample goes to a CSV file, at 100 Hz by default.
- **Training data:** recordings are cut into gait cycles and saved as one JSON file per trial, ready to load as `(cycles, 100, features)` arrays.

## Repository layout

```
OmniFish.bat                  Windows: double-click to open the GUI
requirements.txt
config/
├── tail.yaml                 all settings (motor, motion, muscle model)
└── 99-dynamixel-latency.rules   Linux only: udev rule for the USB latency
omnifish/
├── gui.py                    PyQt5 / pyqtgraph GUI           (python -m omnifish)
├── run.py                    one run from the command line   (python -m omnifish.run)
├── controller.py             the control loop (background thread)
├── tail_motor.py             Dynamixel driver, serial port detection
├── config.py                 default settings, config file loading, checks
├── recording.py              CSV recorder and loaders
├── cycles.py                 cycle cutting, JSON export, dataset loading
├── gait_cycle_cut.py         OnlineGaitSegmenter (cycle cut rule)
├── waveforms.py              sine, SO(2) CPG, cycle counter
├── muscle_model.py           adaptive impedance (muscle) model
└── esn.py                    live ESN cycle classifier (NumPy only)
classifier/
├── esn_classifier.py         train + evaluate the ESN classifier
└── env_pred.py               ESN model (copy from InteractiveSearchLocomotion)
```

Recordings go to `recordings/`, which is not tracked by git.

## Install (Windows)

1. Install **Python 3.10 or newer** from python.org. Tick *"Add python.exe to PATH"* in the installer.
2. Get the code and install the packages. In a terminal (PowerShell or Command Prompt):
   ```bat
   git clone -b windows https://github.com/runjanna26/OmniFish-VISTEC.git OmniFish
   cd OmniFish
   python -m pip install -r requirements.txt
   ```
   If you prefer a virtual environment, run `python -m venv .venv` and `.venv\Scripts\activate` before the `pip install`.
3. Plug in the U2D2. Windows installs the FTDI driver by itself, and the adapter appears as a COM port, for example `COM8`. You can check it in Device Manager under *Ports (COM & LPT)*.

On Linux, the same `pip install -r requirements.txt` works. Also add yourself to the `dialout` group once: `sudo usermod -aG dialout $USER`, then log out and in.

## USB latency: needed for 100 Hz

The FTDI driver waits up to 16 ms before passing on each reply from the motor. That caps the loop at about 62 Hz. Set the wait to 1 ms once per computer and adapter:

- **Windows:**
  1. In Device Manager, open *Ports (COM & LPT)*, then *USB Serial Port (COMx)*.
  2. Go to *Port Settings*, then *Advanced…*.
  3. Set **Latency Timer (msec) = 1** and click OK.
  4. Unplug and replug the U2D2.
- **Linux:** `echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`. To make it permanent, use the udev rule in `config/99-dynamixel-latency.rules`.

If the latency is still above 1 ms when you connect, the program warns you and says how to fix it.

## Run

### GUI

Double-click **`OmniFish.bat`**, or run:

```bat
python -m omnifish
```

1. **Connect.** The GUI connects at startup to the last port you used, or to the first U2D2 it finds (**Auto**). To use a different port, pick it in the **Port** list (or type it, e.g. `COM8`) and click **Connect**. If connecting fails, the bottom line says why: no adapter found, port in use, or motor not answering.
2. **Set the motion and control:**
   - Sine or CPG, with center, amplitude and frequency. Sliders have −/+ buttons for fine steps.
   - Run length as **Duration** or **Cycles**.
   - Control as **Position** or **Muscle model**, with a, b and β.
   - **Advanced:** loop rate, torque constant, current limit and safety margin.
3. **Start run / Stop.** The settings are read when a run starts, so changes made during a run apply from the next run. After every run, the tail returns to the center.
4. **Recording:**
   - With *Record each run automatically* ticked, each run is saved by itself. Otherwise use **Record** and **Stop recording**.
   - The file name can be edited, or built automatically from the settings with **Auto**. It always ends with `_ddmmyyyy_hhmmss`.
   - With *Also save cycles* ticked, the cycle JSON is written when the recording ends.
5. **Live plots** show angle, velocity and current, plus K/D and torque in muscle mode. The time window is adjustable.
6. **Compare recordings tab:**
   - Plots the same sensor across several trials, over time or over the normalised cycle (0–100 %).
   - Exports cycles to JSON.

The GUI saves your last settings, including the port, and restores them next time. They are stored in `%APPDATA%\omnifish\tail_gui.json` on Windows and `~/.config/omnifish/tail_gui.json` on Linux. **Reset to config file** goes back to `config/tail.yaml`.

To use a different settings file: `python -m omnifish --config my_settings.yaml`.

### Command line (no GUI)

One run, recorded to CSV plus the cycle JSON, with the settings from `config/tail.yaml`:

```bat
python -m omnifish.run
python -m omnifish.run --port COM8 --set frequency_hz=0.5 --set run_mode=cycles --set n_cycles=30
python -m omnifish.run --label water --set control=muscle --set muscle_a=0.2 --set max_current_ma=300
python -m omnifish.run --no-record
python -m omnifish.run --help
```

`--no-record` just moves the tail without saving anything. Press Ctrl+C to end a run early. The tail returns to the center and the recording is kept.

## Settings (`config/tail.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `device` | `auto` | Serial port: `auto` (first U2D2 found), `COM8`, `/dev/ttyUSB0`, … |
| `baudrate`, `dxl_id` | 1000000, 1 | Dynamixel bus |
| `position_p_gain`, `position_d_gain` | 800, 3000 | Dynamixel PD gains (position control) |
| `min_angle`, `max_angle` | 0, 180 | Angle scale: 0–4095 ticks ↔ 0–180° |
| `mode` | `sine` | `sine` or `cpg` |
| `center_angle`, `amplitude_deg` | 87, 30 | Wave center and amplitude (degrees on the scale above) |
| `frequency_hz` | 0.1 | Sine frequency |
| `cpg_alpha`, `cpg_phi`, `cpg_rate_hz` | 1.1, 0.1, 50 | SO(2) CPG; frequency ≈ φ · rate / 2π |
| `control_rate_hz` | 100 | Loop rate, which is also the recording rate |
| `run_mode` | `duration` | `duration` or `cycles` |
| `duration_s`, `n_cycles` | 15, 20 | Run length |
| `control` | `position` | `position` or `muscle` |
| `muscle_a`, `muscle_b`, `muscle_beta` | 1.0, 20, 0 | Muscle model: compliance (smaller = stiffer), error sensitivity, velocity-error weight |
| `torque_constant_nm_per_a` | 1.78 | Torque → current conversion. **Set it for your motor** (the default is about an XM430-W350 at 12 V) |
| `max_current_ma` | 1000 | Goal-current limit in muscle control |
| `safety_margin_deg` | 30 | A muscle run stops if the tail goes further than amplitude + this from the center |

**The angle scale is not physical degrees.** The original setup maps the full 0–4095 range to 0–180°, so 1° on this scale is 2° at the shaft. The muscle model works in physical radians, rad/s and Nm.

**Safety:** a run stops by itself if the motor stops answering, after 20 reads in a row (0.2 s at 100 Hz). This covers power loss or a loose cable. If the U2D2 is unplugged during a run, the run stops too. Plug it back in and click **Connect** again.

## Muscle model (impedance control)

`muscle_model.py` is the adaptive impedance controller of Xiong & Manoonpong (ROBIO 2018). With position error e, velocity error ė and track error ε = e + β·ė:

```
F = ε / (a / (1 + b·ε²))      K = F·e      D = F·ė
τ = −F − K·e − D·ė            goal current = τ / torque_constant  (limited to ±max_current_ma)
```

The desired velocity is computed inside the model, as the filtered derivative of the desired position.

During a muscle run the servo is in current mode. It returns to position mode at the center when the run ends, stops, aborts or fails. The torque is briefly off, about 0.1 s, at each mode switch.

**For a first test:** run in air with a small amplitude, a low current limit (about 300 mA) and a stiffer a (about 0.2).

**The servo's speed and current limits matter.** With a fast or large wave, the servo reaches its top speed and the current limit, and changing a or b then makes little visible difference.

## Recordings and training data

Each recording is a folder `recordings/<name>_ddmmyyyy_hhmmss/` that holds:
- `<name>_ddmmyyyy_hhmmss.csv`: one row per control-loop step. Columns:
  - time, target angle, actual angle, velocity (raw), current (mA), frequency, φ
  - K, D, F, torque command, goal current
  - a muscle flag
- `<trial>_cycles.json`: the gait cycles for NN training.

Recordings from the earlier ROS 2 version have the same layout plus a `.db3` bag file. They still open in the Compare tab, which reads their CSV.

**How cycles are cut:**
- **Rule:** a cycle starts at each rising zero-crossing of the commanded angle minus the center, using the `OnlineGaitSegmenter` rule. Values within 1 % of the amplitude count as zero.
- **Partial cycles** before the first crossing and after the last are dropped.
- **Phase is based on time.** 0 % is the exact crossing time, interpolated between the two samples around it, and 100 % is the next crossing. Each cycle is resampled at 100 evenly spaced phases.
  - This is unlike `OnlineGaitSegmenter.normalize_cycle`, which spaces the samples evenly. The time-based phase stays exact when the loop timing varies, as it does more on Windows.
  - The same programmed command therefore gives the same curve in every cycle (spread below 0.1°).
- **Columns:**
  - always: `phase_pct, t_s, target_angle_deg, actual_angle_deg, velocity_rpm, current_ma`
  - added for recordings with impedance data: `stiffness_k, damping_d, feedforward_f, torque_cmd_nm, goal_current_ma`

Loading for training (run Python from the repository folder, or add it to `PYTHONPATH`):

```python
from omnifish.cycles import load_cycles, load_dataset

X, meta = load_cycles('recordings/<recording>/<trial>_cycles.json')   # (n_cycles, 100, n_features)

# Every trial at once. Columns default to those that all files share.
X, labels, trials, columns = load_dataset('recordings/**/*_cycles.json')
```

The label is the first part of the trial name, before the first `_` (for example `air` or `water`). It comes from the GUI's Label field or `--label`.

## Cycle classifier (ESN)

The GUI can classify every tail-beat cycle live, for example "leftup" vs "rightup", with an echo state network (ESN) you train on your recordings.

**1. Train a model** on a computer with PyTorch. The GUI itself does not need it.

```
pip install torch scikit-learn optuna matplotlib
python classifier/esn_classifier.py recordings --classes leftup rightup
```

- **Input:** recording folders or CSVs, or a folder that holds many recordings. The class is the part of each recording name (between `_`) that matches one of `--classes`.
- **Cycles:** cut by `esn.py`, the same code the GUI uses live, so training and live use always match.
- **Model:** `ESN_RR_Classification` in `classifier/env_pred.py`, a copy of InteractiveSearchLocomotion's `model_1_esn_rr/env_pred.py`. Nothing outside this project is needed.
- **Hyperparameters:** found with CMA-ES (Optuna), as in `train_models_esn_rr.ipynb`, with input scaling added. The search only sees training cycles (nested cross-validation). Takes about 2–3 minutes.
- **Input signal:** the current only by default (`--features`). Other signals: `actual_angle_deg`, `velocity_rpm` and the impedance columns.
- **Recordings at several settings** (for example center angles): `--group-by "_c(\d+)_"` also tests every center with a model that never saw it, and makes the search pick settings that carry over to an unseen center. Example with 3 classes recorded at 9 centers:
  ```
  python classifier/esn_classifier.py "recordings/*_08122026_1*" --classes left normal right --features current_ma actual_angle_deg --group-by "_c(\d+)_" --cma-reservoir 100 1500 --out classifier/results/left_normal_right_v2
  ```
  This takes about an hour.
- **Output in `classifier/results/`** (or `--out`):
  - `esn_model.npz`: load this in the GUI
  - `esn_model.pt`: env_pred's own format
  - `confusion_matrix.png`: 5-fold cross-validation, chronological hold-out, and leave one group out (with `--group-by`)
  - `report.txt`

**2. Use it in the GUI** (`python -m omnifish`):
- In the **Cycle classifier** card, click **Load model…**, pick `esn_model.npz`, and tick **Classify each cycle during runs**.
- **When cycles are classified:** each complete cycle, from one rising zero-crossing of the command to the next, is classified in a background thread. That takes about 25–100 ms per cycle, and the control loop is not slowed down.
- **Where results show:** the header shows the latest class and confidence. The card shows the counts for this run and the majority.
- **While recording,** each prediction is also written to `<recording>/<name>_predictions.csv`. Columns: `cycle, start_s, period_s, samples, predicted, confidence, p_<class>...`
- The model and the on/off switch are remembered between sessions.

Use the same motion settings (center, amplitude, frequency, control mode) as the recordings the model was trained on. A model trained on one recording per class may have learned that recording rather than the condition. Check it on new recordings.

## Troubleshooting

| Message | Cause |
|---|---|
| `no serial port found: is the U2D2 plugged in?` | The adapter isn't connected, or its driver isn't installed. |
| `cannot open COM8: … PermissionError / Access is denied` | Another program is using the port: Dynamixel Wizard, another OmniFish window, or a serial monitor. |
| `no answer from Dynamixel ID 1 … is the motor powered?` | The motor has no power, or its ID or baud rate differs from `config/tail.yaml`. |
| `loop reached 62 Hz, below the 100 Hz target` | The USB latency timer is still 16 ms. See *USB latency* above. |
