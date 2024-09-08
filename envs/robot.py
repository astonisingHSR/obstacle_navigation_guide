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
from typing import List, SupportsFloat, Optional, Any, Dict, Tuple
from shapely.geometry import Point, LineString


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
        lidar_readings = []
        lidar_readings_distance = []
        for i in range(self.lidar_num_readings):
            scan_angle = start_scan_angle + i * np.deg2rad(self.lidar_resolution_degree)
            min_distance = self.single_laser_scan(scan_angle, obstacles)
            # 计算激光线段的终点
            ray_vec_end = self.position + min_distance * np.array([
                math.cos(scan_angle),
                math.sin(scan_angle)
            ])
            # 更新lidar readings
            lidar_readings.append([self.position, ray_vec_end])
            lidar_readings_distance.append(min_distance)

        return {
            'distance': distance,
            'heading2target': heading2target,
            "lidar_readings": lidar_readings,
            "lidar_readings_distance": lidar_readings_distance,
        }

    def single_laser_scan(self, laser_angle: float, obstacles: List[Dict[str, Any]]) -> float:
        """
        Compute the distance to the closest obstacle in a single laser scan.
        :param laser_angle: the angle of the laser in radians
        :param obstacles: the obstacles as a list of dicts: {"center": array([x, y]), "radius": radius}
        :return: the distance to the closest obstacle
        """
        # 生成射线
        ray_vec_end = self.position + self.lidar_range * np.array([math.cos(laser_angle), math.sin(laser_angle)])
        ray_line = LineString([Point(self.position), Point(ray_vec_end)])

        min_distance = self.lidar_range
        intersect_point = Point(ray_vec_end)
        for obstacle in obstacles:
            shape_obs = Point(obstacle["center"]).buffer(obstacle["radius"])
            intersection = ray_line.intersection(shape_obs)
            if not intersection.is_empty:
                if intersection.geom_type == 'Point':
                    intersect_point = intersection
                elif intersection.geom_type == 'LineString':
                    intersect_point = Point(intersection.coords[0])
                min_distance = min(min_distance, Point(self.position).distance(intersect_point))

        return min_distance
