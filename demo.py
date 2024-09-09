#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：demo.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/8/21 下午7:51 
'''

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import torch.multiprocessing as mp


class LidarSimulator:
    def __init__(self, max_range=5.0, angle_resolution=np.pi / 18):
        self.max_range = max_range
        self.angle_resolution = angle_resolution
        self.angles = np.arange(-np.pi, np.pi, self.angle_resolution)

    def simulate(self, robot_position, obstacles):
        """
        模拟从机器人位置出发的LiDAR观测结果。
        :param robot_position: 机器人位置 (x, y)
        :param obstacles: 障碍物列表，每个障碍物为 (x, y, radius)
        :return: 观测结果，角度和距离的配对
        """
        x_robot, y_robot = robot_position
        lidar_readings = []

        for angle in self.angles:
            distance = self.max_range
            for obstacle in obstacles:
                x_obst, y_obst, radius = obstacle
                # 计算从机器人到障碍物中心的向量
                dx = x_obst - x_robot
                dy = y_obst - y_robot
                # 计算向量与LiDAR射线之间的角度差
                angle_diff = np.arctan2(dy, dx) - angle
                # 计算从机器人到障碍物中心的直线距离
                dist_to_center = np.sqrt(dx ** 2 + dy ** 2)

                # 判断LiDAR射线是否击中障碍物边缘
                if abs(angle_diff) < np.arcsin(radius / dist_to_center):
                    # 计算射线与障碍物边缘相交的点到机器人的距离
                    intersect_dist = dist_to_center * np.cos(np.arcsin(radius / dist_to_center))
                    distance = min(distance, intersect_dist)

            lidar_readings.append((angle, distance))

        return lidar_readings


# 示例数据
robot_position = (0, 0)  # 机器人位于原点
obstacles = [(-2, 2, 1), (2, -2, 1)]  # 两个障碍物，分别位于 (-2, 2) 和 (2, -2)，半径为1

simulator = LidarSimulator()
lidar_data = simulator.simulate(robot_position, obstacles)

# 绘制LiDAR观测
fig, ax = plt.subplots()
ax.set_xlim([-10, 10])
ax.set_ylim([-10, 10])

# 绘制障碍物
for obstacle in obstacles:
    circle = Circle(obstacle[:2], obstacle[2], edgecolor='b', facecolor='none')
    ax.add_patch(circle)

for angle, distance in lidar_data:
    end_x = robot_position[0] + distance * np.cos(angle)
    end_y = robot_position[1] + distance * np.sin(angle)
    ax.plot([robot_position[0], end_x], [robot_position[1], end_y], 'r')  # 绘制LiDAR射线

plt.show()

print(mp.cpu_count() - 1)