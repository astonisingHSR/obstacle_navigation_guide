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
            constant_speed: Optional[float] = None,
            max_acceleration: Optional[float] = None,
    ):
        self.constant_speed = constant_speed if constant_speed is not None else 0.5

        self.time = 0.0
        self.position = np.array([0, 0], dtype=np.float32)
        self.velocity = np.array([0, 0], dtype=np.float32)
        self.heading = math.atan2(self.velocity[1], self.velocity[0])

        self.max_acceleration = max_acceleration if max_acceleration is not None else 0.2  # m/s^2

    def set_init_condition(self, position: np.ndarray, velocity: np.ndarray):
        self.time = 0.0
        self.position = position
        self.velocity = velocity
        self.heading = math.atan2(self.velocity[1], self.velocity[0])

    def next(self, acceleration: SupportsFloat, dt: SupportsFloat) -> Dict[str, Any]:
        """
        Compute the next state of the robot given the angular speed and time step.
        :param acceleration: the angular speed of the robot in radians per second
        :param dt: the time step in seconds
        :return: a dictionary containing the next position and velocity of the robot
        """
        acceleration = np.clip(acceleration, -self.max_acceleration, self.max_acceleration)

        self.position += self.velocity * dt
        self.heading += acceleration / self.constant_speed * dt
        self.velocity = np.array([
            self.constant_speed * math.cos(self.heading),
            self.constant_speed * math.sin(self.heading)
        ])

    def get_state(self) -> np.ndarray:
        return np.concatenate([self.position, self.velocity])

    def seek(
            self,
            target_position: np.ndarray,
            max_num_obstacles: int,
            obstacles: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compute the angular speed needed to reach the target position.
        :param target_position: the target position as a numpy array
        :param max_num_obstacles: the maximum number of obstacles
        :param obstacles: the obstacles as a list of dicts: {"center": array([x, y]), "radius": radius}
        :return: a dictionary containing the angular speed and time step needed to reach the target position
        """
        rob2tar_vec = target_position - self.position
        heading2target = math.atan2(rob2tar_vec[1], rob2tar_vec[0])
        distance = np.linalg.norm(rob2tar_vec)
        heading_error = heading2target - self.heading
        los_rate = self.constant_speed * math.sin(heading_error) / distance

        if heading_error < - np.pi * 2.0:
            heading_error += np.pi * 2.0
        elif heading_error > np.pi * 2.0:
            heading_error -= np.pi * 2.0

        obstacles_info = np.zeros((max_num_obstacles, 6), dtype=np.float32)
        # 暂时只考虑圆形障碍物, 按照距离d1升序排序
        # [d1, d2, d3, theta1, theta2, theta3]
        # d1, d2, d3: 到障碍物最近距离，到两个切点的距离
        # theta1, theta2, theta3: 到最近点的角度，到切点的角度
        if len(obstacles) > 0:
            tmp_obs_info = []
            for obstacle in obstacles:
                # 计算点P到圆心的向量
                vector_to_center = self.position - obstacle['center']
                norm = np.linalg.norm(vector_to_center)

                if norm <= obstacle['radius']:
                    # 点P在障碍物内部
                    d1 = d2 = d3 = norm - obstacle['radius']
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
                tmp_obs_info.append(np.array([d1, d2, d3, theta1, theta2, theta3], dtype=np.float32))
            # 按照距离d1升序排序
            tmp_obs_info = np.array(tmp_obs_info)
            tmp_obs_info = tmp_obs_info[tmp_obs_info[:, 0].argsort()]
            obstacles_info[:len(obstacles)] = tmp_obs_info

        return {
            'distance': distance,
            'heading2target': heading2target,
            "heading_error": heading_error,
            "los_rate": los_rate,
            "obstacles_info": obstacles_info
        }
