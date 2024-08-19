#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：robot.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/8/19 下午8:03 
'''

import numpy as np
import math
from typing import List, SupportsFloat, Optional, Any, Dict

class Robot(object):
    def __init__(
            self,
            position: Optional[np.ndarray] = None,
            velocity: Optional[SupportsFloat] = None,
            heading: Optional[SupportsFloat] = None,
    ):
        self.position = position if position is not None else np.array([0, 0], dtype=np.float32)
        self.velocity = velocity if velocity is not None else 0.5
        self.heading = heading if heading is not None else 0.0

        self.max_angular_speed = np.deg2rad(5.0)  # rad/s

    def next(self, angular_speed: SupportsFloat, dt: SupportsFloat) -> Dict[str, Any]:
        """
        Compute the next state of the robot given the angular speed and time step.
        :param angular_speed: the angular speed of the robot in radians per second
        :param dt: the time step in seconds
        :return: a dictionary containing the next position and velocity of the robot
        """
        angular_speed = np.clip(angular_speed, -self.max_angular_speed, self.max_angular_speed)
        cur_vel_vec = self.velocity * np.array([math.cos(self.heading), math.sin(self.heading)], dtype=np.float32)
        self.position += cur_vel_vec * dt
        self.heading += angular_speed * dt
        next_vel_vec = self.velocity * np.array([math.cos(self.heading), math.sin(self.heading)], dtype=np.float32)

        return {
            'position': self.position,
           'velocity': next_vel_vec,
        }

    def seek(self, target_position: np.ndarray, obstacles: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Compute the angular speed needed to reach the target position.
        :param target_position: the target position as a numpy array
        :param obstacles: the obstacles as a list of dicts: {"center": array([x, y]), "radius": radius}
        :return: a dictionary containing the angular speed and time step needed to reach the target position
        """
        rob2tar_vec = target_position - self.position
        heading2target = math.atan2(rob2tar_vec[1],rob2tar_vec[0])
        distance = np.linalg.norm(rob2tar_vec)
        heading_error = heading2target - self.heading

        if heading_error < - np.pi * 2.0:
            heading_error += np.pi * 2.0
        elif heading_error > np.pi * 2.0:
            heading_error -= np.pi * 2.0

        obs_info = []
        # 暂时只考虑圆形障碍物
        # [d1, d2, d3, theta1, theta2, theta3]
        # d1, d2, d3: 到障碍物最近距离，到两个切点的距离
        # theta1, theta2, theta3: 到最近点的角度，到切点的角度
        for obstacle in obstacles:
            # 计算点P到圆心的向量
            vector_to_center = self.position - obstacle['center']
            norm = np.linalg.norm(vector_to_center)

            if norm <= obstacle['radius']:
                # 点P在障碍物内部
                d1 = d2 = d3 = 0.0
                theta1 = theta2 = theta3 = math.atan2(vector_to_center[1], vector_to_center[0])
            else:
                d1 = norm - obstacle['radius']
                theta1 = math.atan2(vector_to_center[1], vector_to_center[0])


        return {
            'distance': distance,
            'heading_error': heading_error,
        }

