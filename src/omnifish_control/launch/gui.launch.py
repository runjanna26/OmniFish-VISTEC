"""ros2 launch omnifish_control gui.launch.py [config:=/path/tail.yaml]
Starts the tail controller and the control/recording GUI."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('omnifish_control'), 'config', 'tail.yaml')
    gui = Node(package='omnifish_control', executable='tail_gui', name='tail_gui', output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_config),
        Node(package='omnifish_control', executable='tail_controller', name='tail_controller',
             parameters=[LaunchConfiguration('config')], output='screen'),
        gui,
        # closing the GUI window stops everything (motor torque off, port closed)
        RegisterEventHandler(OnProcessExit(target_action=gui, on_exit=[EmitEvent(event=Shutdown())])),
    ])
