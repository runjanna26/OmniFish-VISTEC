from glob import glob

from setuptools import setup

package_name = 'omnifish_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rules')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='OmniFish',
    maintainer_email='todo@example.com',
    description='OmniFish tail controller with ROS 2 data output',
    license='TODO',
    entry_points={
        'console_scripts': [
            'tail_controller = omnifish_control.tail_controller_node:main',
            'tail_gui = omnifish_control.tail_gui:main',
        ],
    },
)
