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
            constant_speed: Optional[float] = 0.5,
            max_acceleration: Optional[float] = 0.3,
            lidar_range: Optional[float] = 2.0,
            lidar_resolution_degree: Optional[float] = 10.0,
    ):
        self.constant_speed = constant_speed
        self.max_acceleration = max_acceleration
        self.lidar_range = lidar_range
        self.lidar_resolution_degree = lidar_resolution_degree
        self.lidar_num_readings = int(180.0 / self.lidar_resolution_degree) + 1

        self.time = 0.0
        self.position = np.array([0, 0], dtype=np.float32)
        self.velocity = np.array([0, 0], dtype=np.float32)
        self.heading = math.atan2(self.velocity[1], self.velocity[0])

    def set_init_condition(self, position: np.ndarray, velocity: np.ndarray):
        self.time = 0.0
        self.position = position
        self.velocity = velocity
        self.heading = math.atan2(self.velocity[1], self.velocity[0])

    def next(self, acceleration: float, dt: SupportsFloat) -> Dict[str, Any]:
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

        return dict(position=self.position, velocity=self.velocity, heading=self.heading)

    def get_state(self) -> np.ndarray:
        return np.concatenate([self.position, self.velocity])

    def seek(
            self,
            target_position: np.ndarray,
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

        if heading_error < - np.pi * 2.0:
            heading_error += np.pi * 2.0
        elif heading_error > np.pi * 2.0:
            heading_error -= np.pi * 2.0

        start_scan_angle = self.heading - np.pi / 2.0
        end_scan_angle = self.heading + np.pi / 2.0
        lidar_readings = [self.lidar_range] * self.lidar_num_readings
        for i in range(self.lidar_num_readings):
            scan_angle = start_scan_angle + i * np.deg2rad(self.lidar_resolution_degree)
            # 生成射线
            ray_vec = self.position + self.lidar_range * np.array([math.cos(scan_angle), math.sin(scan_angle)])
            # 计算射线与障碍物交点
            min_distance = self.lidar_range
            for obstacle in obstacles:
                obstacle_center = obstacle["center"]
                # 使用点到直线的距离公式来计算交点
                distance_to_line = math.fabs(
                    (ray_vec[1] - self.position[1]) * obstacle_center[0] - (ray_vec[0] - self.position[0]) *
                    obstacle_center[1] + ray_vec[0] * self.position[1] - ray_vec[1] * self.position[0]) / math.sqrt(
                    (ray_vec[1] - self.position[1]) ** 2 + (ray_vec[0] - self.position[0]) ** 2)

                if distance_to_line < obstacle["radius"]:
                    # 计算交点到机器人的距离
                    line_length = math.sqrt((ray_vec[1] - self.position[1]) ** 2 + (ray_vec[0] - self.position[0]) ** 2)
                    if line_length < min_distance:
                        min_distance = line_length
            # 更新距离向量
            lidar_readings[int(scan_angle / self.lidar_resolution)] = min_distance
        # 归一化处理
        lidar_readings = np.array(lidar_readings) / self.lidar_range

        return {
            'distance': distance,
            'heading2target': heading2target,
            "lidar_readings": lidar_readings
        }
