"""Driver for the single OmniFish tail servo (Dynamixel X-series, Protocol 2.0).

Two operating modes are used:
  position (3)  the motor's own PD loop follows Goal Position (normal sine / CPG runs)
  current  (0)  the PC sends Goal Current every loop step (muscle-model / impedance runs)
The motor is always left in position mode between runs.

Status replies: the motor is told to answer READ instructions only (Status Return Level 1)
for the whole session, so every write in the control loop is sent without waiting for a reply.
Setup writes and mode switches are verified, because replies are switched on around them.
"""
import math
import os
import sys
import time

from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, PacketHandler, PortHandler
from serial.tools import list_ports

# ---- Control table (X-series) ----
ADDR_MODEL_NUMBER = 0         # 2 bytes
ADDR_OPERATING_MODE = 11
ADDR_TORQUE_ENABLE = 64
ADDR_STATUS_RETURN_LEVEL = 68
ADDR_POSITION_D_GAIN = 80
ADDR_POSITION_P_GAIN = 84
ADDR_GOAL_CURRENT = 102       # 2 bytes, signed, CURRENT_RESOLUTION_MA per unit
ADDR_PROFILE_ACCEL = 108
ADDR_PROFILE_VEL = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_CURRENT = 126    # 2 bytes
ADDR_PRESENT_VELOCITY = 128   # 4 bytes
ADDR_PRESENT_POSITION = 132   # 4 bytes
LEN_PRESENT_BLOCK = 10        # 126..135 = current + velocity + position in ONE round trip

PROTOCOL_VERSION = 2.0
CURRENT_MODE = 0
POSITION_MODE = 3
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0
STATUS_RETURN_READ_ONLY = 1
STATUS_RETURN_ALL = 2         # factory default

CURRENT_RESOLUTION_MA = 2.69  # mA per raw unit
VELOCITY_RPM_PER_UNIT = 0.229
TICKS_PER_REV = 4096          # physical resolution of the X-series encoder
DXL_MIN_POS = 0
DXL_MAX_POS = 4095

MODEL_NAMES = {1000: 'XH430-W210', 1010: 'XH430-W350', 1020: 'XM430-W350', 1030: 'XM430-W210',
               1060: 'XL430-W250', 1100: 'XH540-W150', 1110: 'XH540-W270', 1120: 'XM540-W270',
               1130: 'XM540-W150'}


class TailMotorError(RuntimeError):
    pass


FTDI_VENDOR_ID = 0x0403         # ROBOTIS U2D2 and USB2Dynamixel use FTDI chips


def _ports():
    """Serial ports that have hardware behind them (Linux also lists dozens of unused /dev/ttyS*)."""
    return [p for p in list_ports.comports() if p.hwid and p.hwid != 'n/a']


def list_serial_ports():
    """[(device, description)] of the serial ports on this computer, FTDI adapters first."""
    ports = sorted(_ports(), key=lambda p: (p.vid != FTDI_VENDOR_ID, p.device))
    return [(p.device, p.description or p.device) for p in ports]


def resolve_device(device):
    """'auto' -> the first FTDI adapter (U2D2), or the only serial port; anything else unchanged."""
    if device and device.lower() != 'auto':
        return device
    ports = _ports()
    ftdi = [p.device for p in ports if p.vid == FTDI_VENDOR_ID]
    if ftdi:
        return sorted(ftdi)[0]
    if len(ports) == 1:
        return ports[0].device
    if not ports:
        raise TailMotorError('no serial port found: is the U2D2 plugged in?')
    raise TailMotorError('no U2D2 (FTDI) adapter found; choose the port yourself. Ports: '
                         + ', '.join(p.device for p in ports))


def usb_latency_timer(device):
    """(latency_ms, where) of an FTDI USB-serial adapter such as the U2D2, or (None, None) if unknown.

    The FTDI driver holds incoming bytes for up to this many ms (default 16), so every read
    of the motor waits that long and the control loop tops out near 1000 / latency Hz."""
    if sys.platform.startswith('win'):
        return _windows_latency_timer(device)
    name = os.path.basename(os.path.realpath(device))   # also resolves /dev/serial/by-id/... links
    path = f'/sys/bus/usb-serial/devices/{name}/latency_timer'
    try:
        with open(path) as f:
            return int(f.read().strip()), path
    except (OSError, ValueError):
        return None, None


def _windows_latency_timer(device):
    """Reads the FTDI driver's LatencyTimer for COMx from the registry (read-only, no admin needed)."""
    try:
        import winreg
    except ImportError:
        return None, None
    root = r'SYSTEM\CurrentControlSet\Enum\FTDIBUS'
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as ftdibus:
            for i in range(winreg.QueryInfoKey(ftdibus)[0]):
                adapter = winreg.EnumKey(ftdibus, i)
                try:
                    with winreg.OpenKey(ftdibus, adapter + r'\0000\Device Parameters') as params:
                        if str(winreg.QueryValueEx(params, 'PortName')[0]).upper() != device.upper():
                            continue
                        latency = int(winreg.QueryValueEx(params, 'LatencyTimer')[0])
                        return latency, f'Device Manager > Ports > {device} > Port Settings > Advanced'
                except OSError:
                    continue
    except OSError:
        pass
    return None, None


def latency_advice(device, latency_ms, where):
    """How to set the FTDI latency timer to 1 ms on this system."""
    if sys.platform.startswith('win'):
        return (f'In {where}, set "Latency Timer (msec)" to 1, then unplug and replug the U2D2')
    return (f'echo 1 | sudo tee {where}  (permanent: install config/99-dynamixel-latency.rules, see the file)')


def to_signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


class TailMotor:
    def __init__(self, device, baudrate, dxl_id, min_angle, max_angle):
        self.device = device
        self.baudrate = baudrate
        self.dxl_id = dxl_id
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.port = PortHandler(device)
        self.packet = PacketHandler(PROTOCOL_VERSION)
        self.present = GroupSyncRead(self.port, self.packet, ADDR_PRESENT_CURRENT, LEN_PRESENT_BLOCK)
        self.model_number = None
        self.operating_mode = POSITION_MODE
        self._gains = (800, 3000)
        self._open = False

    @property
    def model_name(self):
        return MODEL_NAMES.get(self.model_number, f'model number {self.model_number}')

    # ---- Angle mapping (original setup: 0..4095 ticks <-> min_angle..max_angle) ----
    def angle_to_dxl(self, angle_deg):
        normalized = (angle_deg - self.min_angle) / (self.max_angle - self.min_angle)
        return int(normalized * (DXL_MAX_POS - DXL_MIN_POS) + DXL_MIN_POS)

    def dxl_to_angle(self, raw):
        return (raw - DXL_MIN_POS) / (DXL_MAX_POS - DXL_MIN_POS) * (self.max_angle - self.min_angle) + self.min_angle

    # ---- Physical units for the muscle model (independent of the GUI angle scale) ----
    def angle_to_rad(self, angle_deg):
        """GUI angle -> physical shaft angle [rad] (4096 ticks = one revolution)."""
        ticks = (angle_deg - self.min_angle) / (self.max_angle - self.min_angle) * (DXL_MAX_POS - DXL_MIN_POS)
        return ticks * 2.0 * math.pi / TICKS_PER_REV

    @staticmethod
    def velocity_to_rad_s(velocity_raw):
        return velocity_raw * VELOCITY_RPM_PER_UNIT * 2.0 * math.pi / 60.0

    # ---- Session ----
    def open(self, p_gain, d_gain, center_angle):
        try:
            opened = self.port.openPort()
        except Exception as error:          # pyserial: port missing, or in use by another program
            raise TailMotorError(f'cannot open {self.device}: {error}') from None
        if not opened:
            raise TailMotorError(f'cannot open port {self.device}')
        self._open = True
        self._gains = (p_gain, d_gain)
        try:
            if not self.port.setBaudRate(self.baudrate):
                raise TailMotorError(f'cannot set baud rate {self.baudrate}')

            # A previous session may have left replies off: turn them on so setup is verified
            self._set_status_return_level(STATUS_RETURN_ALL)
            try:
                self.model_number = self._read2(ADDR_MODEL_NUMBER)
            except TailMotorError as error:
                raise TailMotorError(f'no answer from Dynamixel ID {self.dxl_id} on {self.device} at '
                                     f'{self.baudrate} bps: is the motor powered? ({error})') from None

            self._enter_position_mode(center_angle)

            if not self.present.addParam(self.dxl_id):
                raise TailMotorError(f'GroupSyncRead addParam failed for ID {self.dxl_id}')

            # From here on the motor only answers reads; writes are fire-and-forget
            self._set_status_return_level(STATUS_RETURN_READ_ONLY)
        except Exception:
            self.close()
            raise

    @property
    def is_open(self):
        return self._open

    def close(self):
        if not self._open:
            return
        self._open = False
        try:
            self.packet.write1ByteTxOnly(self.port, self.dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self._set_status_return_level(STATUS_RETURN_ALL)   # leave the motor at its default
        except Exception:
            pass                            # adapter already unplugged: nothing left to tell the motor
        finally:
            self.present.clearParam()
            try:
                self.port.closePort()
            except Exception:
                pass

    # ---- Mode switches (verified writes; torque must be off to change the mode) ----
    def use_current_mode(self):
        """Switch to current control with zero goal current (the tail goes limp until the first command)."""
        self._set_status_return_level(STATUS_RETURN_ALL)
        try:
            self._write(1, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self._write(1, ADDR_OPERATING_MODE, CURRENT_MODE)
            self._write(2, ADDR_GOAL_CURRENT, 0)
            self._write(1, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)
            self.operating_mode = CURRENT_MODE
        finally:
            self._set_status_return_level(STATUS_RETURN_READ_ONLY)

    def use_position_mode(self, center_angle):
        """Back to the motor's own PD position loop, holding center_angle."""
        self._set_status_return_level(STATUS_RETURN_ALL)
        try:
            self._enter_position_mode(center_angle)
        finally:
            self._set_status_return_level(STATUS_RETURN_READ_ONLY)

    def _enter_position_mode(self, center_angle):
        # Mode first: changing the operating mode can reset gains and profiles
        self._write(1, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        self._write(1, ADDR_OPERATING_MODE, POSITION_MODE)
        self._write(4, ADDR_PROFILE_ACCEL, 0)       # 0 = no profile
        self._write(4, ADDR_PROFILE_VEL, 0)
        self._write(2, ADDR_POSITION_P_GAIN, self._gains[0])
        self._write(2, ADDR_POSITION_D_GAIN, self._gains[1])
        self._write(4, ADDR_GOAL_POSITION, self.angle_to_dxl(center_angle))
        self._write(1, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)
        self.operating_mode = POSITION_MODE

    # ---- Loop I/O ----
    def send_goal(self, angle_deg):
        if self.operating_mode == POSITION_MODE:
            self.packet.write4ByteTxOnly(self.port, self.dxl_id, ADDR_GOAL_POSITION, self.angle_to_dxl(angle_deg))

    def send_current(self, current_ma):
        """Goal Current [mA] (current mode only). Returns the value actually sent (rounded to the register)."""
        raw = int(round(current_ma / CURRENT_RESOLUTION_MA))
        self.packet.write2ByteTxOnly(self.port, self.dxl_id, ADDR_GOAL_CURRENT, raw & 0xFFFF)
        return raw * CURRENT_RESOLUTION_MA

    def read_state(self):
        """Returns (angle_deg, velocity_raw, current_mA), or None if the read failed."""
        if self.present.txRxPacket() != COMM_SUCCESS:
            return None
        if not self.present.isAvailable(self.dxl_id, ADDR_PRESENT_CURRENT, LEN_PRESENT_BLOCK):
            return None
        current = self.present.getData(self.dxl_id, ADDR_PRESENT_CURRENT, 2)
        velocity = self.present.getData(self.dxl_id, ADDR_PRESENT_VELOCITY, 4)
        position = self.present.getData(self.dxl_id, ADDR_PRESENT_POSITION, 4)
        return (self.dxl_to_angle(position),
                to_signed(velocity, 32),
                to_signed(current, 16) * CURRENT_RESOLUTION_MA)

    # ---- Helpers ----
    def _read2(self, address):
        value, comm_result, dxl_error = self.packet.read2ByteTxRx(self.port, self.dxl_id, address)
        if comm_result != COMM_SUCCESS:
            raise TailMotorError(f'read of address {address} failed: {self.packet.getTxRxResult(comm_result)}')
        return value

    def _write(self, size, address, value):
        write = {1: self.packet.write1ByteTxRx,
                 2: self.packet.write2ByteTxRx,
                 4: self.packet.write4ByteTxRx}[size]
        comm_result, dxl_error = write(self.port, self.dxl_id, address, value)
        if comm_result != COMM_SUCCESS:
            raise TailMotorError(f'write to address {address} failed: {self.packet.getTxRxResult(comm_result)}')
        if dxl_error != 0:
            raise TailMotorError(f'write to address {address} rejected: {self.packet.getRxPacketError(dxl_error)}')

    def _set_status_return_level(self, level):
        # Sent without waiting: whether the motor replies depends on the level being changed.
        # Any reply that does arrive is discarded so it cannot be mistaken for the next read.
        self.packet.write1ByteTxOnly(self.port, self.dxl_id, ADDR_STATUS_RETURN_LEVEL, level)
        time.sleep(0.02)
        self.port.ser.reset_input_buffer()
