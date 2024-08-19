#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：obstacle_navigation_guide
@File    ：robot.py
@IDE     ：PyCharm
@Author  ：HongShaoRou
@Date    ：2024/8/19 下午8:03
"""

import numpy as np
import math
from typing import List, SupportsFloat, Optional, Any, Dict


class Robot(object):
    def __init__(
            self,
            position: Optional[np.ndarray] = None,
            velocity: Optional[np.ndarray] = None,
            constant_speed: Optional[float] = None,
    ):
        self.position = position.astype(np.float32) if position is not None else np.array([0, 0], dtype=np.float32)
        self.constant_speed = constant_speed if constant_speed is not None else 1.0
        if velocity is not None:
            velocity = velocity.astype(np.float32)
            self.velocity = velocity / np.linalg.norm(velocity) * self.constant_speed
        else:
            vel_vec = np.array([1.0, 1.0], dtype=np.float32)
            vel_vec = vel_vec / np.linalg.norm(vel_vec)
            self.velocity = vel_vec * self.constant_speed

        self.heading = math.atan2(self.velocity[1], self.velocity[0])

        self.max_angular_speed = np.deg2rad(5.0)  # rad/s

    def next(self, angular_speed: SupportsFloat, dt: SupportsFloat) -> Dict[str, Any]:
        """
        Compute the next state of the robot given the angular speed and time step.
        :param angular_speed: the angular speed of the robot in radians per second
        :param dt: the time step in seconds
        :return: a dictionary containing the next position and velocity of the robot
        """
        angular_speed = np.clip(angular_speed, -self.max_angular_speed, self.max_angular_speed)

        self.position += self.velocity * dt
        self.heading += angular_speed * dt
        self.velocity = np.array([
            self.constant_speed * math.cos(self.heading),
            self.constant_speed * math.sin(self.heading)
        ])

        return {
            'position': self.position,
            'velocity': self.velocity,
        }

    def seek(self, target_position: np.ndarray, obstacles: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Compute the angular speed needed to reach the target position.
        :param target_position: the target position as a numpy array
        :param obstacles: the obstacles as a list of dicts: {"center": array([x, y]), "radius": radius}
        :return: a dictionary containing the angular speed and time step needed to reach the target position
        """
        rob2tar_vec = target_position - self.position
        heading2target = math.atan2(rob2tar_vec[1], rob2tar_vec[0])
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
                if np.isclose(norm, 0.0):
                    theta1 = theta2 = theta3 = 0.0
                else:
                    theta1 = theta2 = theta3 = math.atan2(vector_to_center[1], vector_to_center[0])
            else:
                d1 = norm - obstacle['radius']
                theta1 = math.atan2(vector_to_center[1], vector_to_center[0])
                d2 = d3 = math.sqrt(norm ** 2 - obstacle['radius'] ** 2)
                theta2 = theta1 - math.asin(obstacle['radius'] / norm)
                theta3 = theta1 + math.asin(obstacle['radius'] / norm)
                if theta2 > np.pi:
                    theta2 -= 2 * np.pi
                elif theta2 < -np.pi:
                    theta2 += 2 * np.pi

                if theta3 > np.pi:
                    theta3 -= 2 * np.pi
                elif theta3 < -np.pi:
                    theta3 += 2 * np.pi
            obs_info.append(np.array([d1, d2, d3, theta1, theta2, theta3], dtype=np.float32))

        return {
            'distance': distance,
            'heading_error': heading_error,
            "obstacles_info": obs_info
        }
