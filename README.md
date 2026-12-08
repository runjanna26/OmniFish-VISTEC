# OmniFish tail controller (VISTEC)

ROS 2 Humble control, recording and data tools for the OmniFish robotic fish tail. The tail is driven by one Dynamixel X-series servo (Protocol 2.0, ID 1).

- **Motion:** a sine wave or an SO(2) CPG around a center angle.
- **Run length:** a set duration, or a set number of complete tail-beat cycles (useful when collecting data at different frequencies).
- **Control:**
  - **Position:** the Dynamixel's own PD loop follows the commanded angle.
  - **Muscle model:** adaptive impedance control. Every step the PC computes stiffness K, damping D and feedforward F from the tracking error and sends the torque as goal current.
- **Recording:** every control-loop sample is published on ROS 2 and recorded to a rosbag2 bag, optionally also to CSV.
- **GUI:** live control and plots, a record button, and a page for comparing trials.
- **Training data:** recordings are cut into gait cycles and saved as one JSON file per trial, ready to load as `(cycles, 100, features)` arrays.

## Repository layout

```
src/
├── omnifish_interfaces/          TailSample.msg (one control-loop sample)
└── omnifish_control/
    ├── omnifish_control/
    │   ├── tail_controller_node.py   ROS 2 node: runs the tail, publishes samples
    │   ├── tail_motor.py             Dynamixel driver (position and current mode)
    │   ├── waveforms.py              sine, SO(2) CPG, cycle counter
    │   ├── muscle_model.py           adaptive impedance (muscle) model
    │   ├── tail_gui.py               PyQt5 / pyqtgraph GUI
    │   ├── cycles.py                 cycle cutting, JSON export, dataset loading
    │   ├── gait_cycle_cut.py         OnlineGaitSegmenter (cycle cut rule)
    │   └── esn.py                    live ESN cycle classifier (NumPy only)
    ├── config/tail.yaml              all parameters
    ├── config/99-dynamixel-latency.rules   udev rule: USB latency 1 ms
    └── launch/                       gui.launch.py, tail.launch.py
classifier/
├── esn_classifier.py                 train + evaluate the ESN classifier
└── env_pred.py                       ESN model (copy from InteractiveSearchLocomotion)
```

The repository root is the colcon workspace. `build/`, `install/`, `log/` and `bags/` (recordings) are not tracked.

## Requirements

- Ubuntu 22.04 with ROS 2 Humble
- Hardware: Dynamixel X-series servo with a U2D2 (or another FTDI USB adapter), at 1 Mbps on `/dev/ttyUSB0`
- Packages:
  ```bash
  sudo apt install ros-humble-dynamixel-sdk ros-humble-rosbag2-py python3-pyqt5 python3-numpy python3-scipy
  pip install --user pyqtgraph      # or: sudo apt install python3-pyqtgraph
  ```
- Serial port access:
  ```bash
  sudo usermod -aG dialout $USER    # then log out and in
  ```

## Build

```bash
git clone git@github.com:runjanna26/OmniFish-VISTEC.git OmniFish
cd OmniFish
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

If `python3` on your PATH is not the system Python (for example pyenv or conda), build with the system one instead:

```bash
PATH=/usr/bin:$PATH colcon build --symlink-install
```

## USB latency (needed for 100 Hz)

The FTDI driver waits up to 16 ms before passing on each reply, which caps the control and recording loop at about 62 Hz. Set the wait to 1 ms.

For this session only:

```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
```

Permanently, with the udev rule (unplug and replug the adapter afterwards):

```bash
sudo cp src/omnifish_control/config/99-dynamixel-latency.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

If the latency is still too high, the controller logs a warning at startup.

## Run

### With the GUI (recommended)

```bash
ros2 launch omnifish_control gui.launch.py
```

This starts the controller and the GUI. Closing the GUI shuts both down.

**Live control tab**
- **Motion:**
  - Sine or CPG, with center, amplitude and frequency. Sliders have −/+ buttons for fine steps.
  - Run length as **Duration** or **Cycles**.
  - Control as **Position** or **Muscle model** (with a, b and β).
  - **Advanced:** loop rate, torque constant, current limit and safety margin.
- **Start / Stop.** Start sends the current settings to the controller. **Apply only** sends them without starting a run. Settings are read when a run starts, so changes made during a run apply from the next run.
- **Recording:**
  - The file name can be edited, or built automatically from the settings with **Auto**. It always ends with `_ddmmyyyy_hhmmss`.
  - Options: a CSV copy, cycle JSON export, and auto-record on Start.
- **Live plots:** angle, velocity and current, plus K/D and torque in muscle mode. The time window is adjustable.

**Compare recordings tab**
- Plots the same sensor across several trials, over time or over the normalised cycle (0–100 %).
- Exports cycles to JSON.

The GUI saves your last settings to `~/.config/omnifish/tail_gui.json` and restores them on the next start.

### Without the GUI

```bash
ros2 launch omnifish_control tail.launch.py                                # controller only
ros2 launch omnifish_control tail.launch.py mode:=cpg record:=true label:=water

ros2 param set /tail_controller frequency_hz 0.5      # change settings between runs
ros2 service call /tail/start std_srvs/srv/Trigger    # start one run
ros2 service call /tail/stop  std_srvs/srv/Trigger    # stop early
```

## ROS interface

| Name | Type | Description |
|---|---|---|
| `/tail/samples` | `omnifish_interfaces/TailSample` | One message per control-loop step |
| `/tail/running` | `std_msgs/Bool` (latched) | True while a run is in progress |
| `/tail/start` | `std_srvs/Trigger` | Start one run; parameters are re-read |
| `/tail/stop` | `std_srvs/Trigger` | End the current run |

`TailSample` holds:
- the run: time, mode, control (`position` or `muscle`), frequency, φ
- the angles: target and actual
- the motor readings: velocity (raw) and current (mA)
- the muscle model's values: K, D, F, torque command (Nm) and goal current (mA). These are 0 in position control.

## Parameters (`config/tail.yaml`)

| Parameter | Default | Meaning |
|---|---|---|
| `device`, `baudrate`, `dxl_id` | `/dev/ttyUSB0`, 1000000, 1 | Serial port and servo |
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

Recordings go to `bags/<name>_ddmmyyyy_hhmmss/`:
- `<name>_0.db3` and `metadata.yaml`: the rosbag2 bag of `/tail/samples`
- `<name>.csv`: optional CSV copy
- `<trial>_cycles.json`: gait cycles for NN training

**How cycles are cut:**
- **Rule:** a cycle starts at each rising zero-crossing of the commanded angle minus the center, using the `OnlineGaitSegmenter` rule. Values within 1 % of the amplitude count as zero.
- **Partial cycles** before the first crossing and after the last are dropped.
- **Resampling:** each cycle is resampled to 100 points.
- **Columns:**
  - always: `phase_pct, t_s, target_angle_deg, actual_angle_deg, velocity_rpm, current_ma`
  - added for recordings with impedance data: `stiffness_k, damping_d, feedforward_f, torque_cmd_nm, goal_current_ma`

Loading for training:

```python
from omnifish_control.cycles import load_cycles, load_dataset

X, meta = load_cycles('bags/<recording>/<trial>_cycles.json')      # (n_cycles, 100, n_features)

# Every trial at once. Columns default to those that all files share.
X, labels, trials, columns = load_dataset('bags/**/*_cycles.json')
```

The label is the first part of the trial name, before the first `_` (for example `air` or `water`). It comes from the GUI's Label field.

## Cycle classifier (ESN)

The GUI can classify every tail-beat cycle live, for example "leftup" vs "rightup", with an echo state network (ESN) you train on your recordings.

**1. Train a model** on a computer with PyTorch. The GUI itself does not need it.

```
pip install torch scikit-learn optuna matplotlib
python3 classifier/esn_classifier.py bags --classes leftup rightup
```

- **Input:** recording folders or CSVs, or a folder that holds many recordings. The class is the part of each recording name (between `_`) that matches one of `--classes`.
- **Cycles:** cut from the CSV by `omnifish_control/esn.py`, the same code the GUI uses live, so training and live use always match. Record with "Also save CSV" on; the cycle JSON files are not used.
- **Model:** `ESN_RR_Classification` in `classifier/env_pred.py`, a copy of InteractiveSearchLocomotion's `model_1_esn_rr/env_pred.py`. Nothing outside this project is needed.
- **Hyperparameters:** found with CMA-ES (Optuna), as in `train_models_esn_rr.ipynb`, with input scaling added. The search only sees training cycles (nested cross-validation). Takes about 2–3 minutes.
- **Input signal:** the current only by default (`--features`). Other signals: `actual_angle_deg`, `velocity_rpm` and the impedance columns.
- **Recordings at several settings** (for example center angles): `--group-by '_c(\d+)_'` also tests every center with a model that never saw it, and makes the search pick settings that carry over to an unseen center. Example with 3 classes recorded at 9 centers:
  ```
  python3 classifier/esn_classifier.py "bags/*_08122026_1*" --classes left normal right \
      --features current_ma actual_angle_deg --group-by '_c(\d+)_' --cma-reservoir 100 1500 \
      --out classifier/results/left_normal_right_v2
  ```
  This takes about an hour.
- **Output in `classifier/results/`** (or `--out`):
  - `esn_model.npz`: load this in the GUI
  - `esn_model.pt`: env_pred's own format
  - `confusion_matrix.png`: 5-fold cross-validation, chronological hold-out, and leave one group out (with `--group-by`)
  - `report.txt`

**2. Use it in the GUI** (`ros2 launch omnifish_control gui.launch.py`):
- In the **Cycle classifier** card, click **Load model…**, pick `esn_model.npz`, and tick **Classify each cycle during runs**.
- **When cycles are classified:** each complete cycle, from one rising zero-crossing of the command to the next, is classified in a background thread. That takes about 25–100 ms per cycle, and the control loop is not slowed down.
- **Where results show:** the header shows the latest class and confidence. The card shows the counts for this run and the majority.
- **While recording,** each prediction is also written to `<recording>/<name>_predictions.csv`. Columns: `cycle, start_s, period_s, samples, predicted, confidence, p_<class>...`
- The model and the on/off switch are remembered between sessions.

Use the same motion settings (center, amplitude, frequency, control mode) as the recordings the model was trained on. A model trained on one recording per class may have learned that recording rather than the condition. Check it on new recordings.
