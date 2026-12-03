# One control-loop sample of the OmniFish tail (replaces one row of the old CSV files)
std_msgs/Header header

string mode                 # "sine" or "cpg"
float64 t                   # [s] time since the run started
float64 target_angle_deg    # commanded angle
float64 actual_angle_deg    # measured angle
int32 velocity_raw          # Present Velocity register, signed (0.229 rev/min per unit)
float64 current_ma          # Present Current [mA]
float64 frequency_hz        # sine: set frequency | cpg: approx. phi * cpg_rate_hz / (2*pi)
float64 phi                 # cpg: phi [rad per CPG step] | sine: 0

# Impedance (muscle model). All 0 when control == "position" (the Dynamixel's own PD loop).
string control              # "position" | "muscle" (adaptive impedance, motor in current control)
float64 stiffness_k         # K [Nm/rad]
float64 damping_d           # D [Nm*s/rad]
float64 feedforward_f       # F [Nm]
float64 torque_cmd_nm       # muscle torque command tau = -F - K*e - D*de  [Nm]
float64 goal_current_ma     # current sent to the motor (tau / torque_constant, after the current limit)
