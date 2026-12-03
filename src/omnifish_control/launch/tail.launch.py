"""ros2 launch omnifish_control tail.launch.py [mode:=sine|cpg] [record:=true label:=water] [config:=/path/tail.yaml]"""
import os
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    config = LaunchConfiguration('config').perform(context)
    mode = LaunchConfiguration('mode').perform(context)
    record = LaunchConfiguration('record').perform(context).lower() in ('1', 'true', 'yes')
    label = LaunchConfiguration('label').perform(context)
    bag_dir = LaunchConfiguration('bag_dir').perform(context)

    parameters = [config]
    if mode:
        parameters.append({'mode': mode})

    actions = [Node(package='omnifish_control', executable='tail_controller',
                    name='tail_controller', parameters=parameters, output='screen')]
    if record:
        stamp = datetime.now().strftime('%d%m%Y_%H%M%S')   # ddmmyyyy_hhmmss, same as the GUI
        name = f'{label}_{mode or "config"}_{stamp}'
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-o', os.path.join(bag_dir, name), '/tail/samples'],
            output='log'))
    return actions


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('omnifish_control'), 'config', 'tail.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_config),
        DeclareLaunchArgument('mode', default_value='', description='sine | cpg (empty: use config)'),
        DeclareLaunchArgument('record', default_value='false', description='record /tail/samples to a bag'),
        DeclareLaunchArgument('label', default_value='air', description='bag name prefix, e.g. air / water'),
        DeclareLaunchArgument('bag_dir', default_value='bags'),
        OpaqueFunction(function=_setup),
    ])
