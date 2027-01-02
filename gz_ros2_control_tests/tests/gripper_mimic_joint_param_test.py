#!/usr/bin/env python3
# Copyright 2027 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import unittest

from ament_index_python.packages import get_package_share_directory
from controller_manager.test_utils import (
    check_controllers_running,
    check_node_running
)
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from launch_testing.util import KeepAliveProc
import psutil
import pytest
import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

DRIVER = 'right_finger_joint'
# The plugin exports the state of a mimic joint under the name with this suffix
FOLLOWER = 'left_finger_joint_mimic'
TARGET = 0.30


# The follower is only driven by the plugin (no <mimic> tag in the URDF), and the mimicked
# joint declares the velocity state interface first.
@pytest.mark.rostest
def generate_test_description():
    launch_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('gz_ros2_control_demos'),
                'launch/gripper_mimic_joint_example_param.launch.py',
            )
        ),
        launch_arguments={'gz_args': '--headless-rendering -s'}.items(),
    )

    return LaunchDescription([launch_include, KeepAliveProc(), ReadyToTest()])


class TestFixture(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        for proc in psutil.process_iter():
            # check whether the process name matches
            if proc.name() == 'ruby' or 'gz sim' in proc.name():
                # up to version 9 of gz-sim
                proc.kill()
            if 'gz-sim' in proc.name():
                # from version 10 of gz-sim
                proc.kill()
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node('test_node')

    def tearDown(self):
        self.node.destroy_node()

    def _spin_until(self, condition, timeout_sec):
        end_time = self.node.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        while self.node.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if condition():
                return True
        return False

    def test_node_start(self, proc_output):
        check_node_running(self.node, 'robot_state_publisher')

    def test_follower_moves_with_mimicked_joint(self):
        check_controllers_running(self.node, ['gripper_controller', 'joint_state_broadcaster'])

        positions = {}
        seen_names = set()

        def on_joint_state(msg):
            seen_names.add(tuple(msg.name))
            positions.update(dict(zip(msg.name, msg.position)))

        self.node.create_subscription(JointState, '/joint_states', on_joint_state, 10)
        publisher = self.node.create_publisher(
            Float64MultiArray, '/gripper_controller/commands', 10)

        self.assertTrue(
            self._spin_until(lambda: DRIVER in positions and FOLLOWER in positions, 10.0),
            f'Expected {DRIVER} and {FOLLOWER} in /joint_states, got {seen_names}')
        driver_start = positions[DRIVER]
        follower_start = positions[FOLLOWER]

        command = Float64MultiArray()
        command.data = [TARGET]

        def driver_reached_target():
            publisher.publish(command)
            return abs(positions[DRIVER] - TARGET) < 0.01

        self.assertTrue(
            self._spin_until(driver_reached_target, 20.0),
            f'{DRIVER} did not reach {TARGET}, it is at {positions[DRIVER]}')

        # Let the follower catch up, its velocity command follows the driver's velocity
        self._spin_until(lambda: False, 2.0)

        driver_moved = positions[DRIVER] - driver_start
        follower_moved = positions[FOLLOWER] - follower_start
        self.assertGreater(driver_moved, 0.1)
        self.assertGreater(
            follower_moved, 0.5 * driver_moved,
            f'{FOLLOWER} moved {follower_moved} while {DRIVER} moved {driver_moved}')
