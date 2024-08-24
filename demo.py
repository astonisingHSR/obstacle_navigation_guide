#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：demo.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/8/21 下午7:51 
'''

import random
import math
import numpy as np


def distance_between_circles(c1, c2):
    dx = c1['x'] - c2['x']
    dy = c1['y'] - c2['y']
    return math.sqrt(dx ** 2 + dy ** 2)


def do_circles_overlap(c1, c2):
    dist_centers = distance_between_circles(c1, c2)
    return dist_centers < (c1['radius'] + c2['radius'])


def generate_circles(count, canvas_width, canvas_height, min_radius, max_radius):
    circles = []

    while len(circles) < count:
        radius = random.uniform(min_radius, max_radius)
        x = random.uniform(radius, canvas_width - radius)
        y = random.uniform(radius, canvas_height - radius)

        new_circle = {'x': x, 'y': y, 'radius': radius}

        if all(not do_circles_overlap(new_circle, existing_circle) for existing_circle in circles):
            circles.append(new_circle)

    return circles


# 示例：生成5个圆，画布大小为1000x1000，半径范围为10到50
circles = generate_circles(5, 1000, 1000, 10, 50)
print(circles)

a = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
print(np.mean(a, axis=0))
print(np.var(a,  axis=0))
print(np.std(a, axis=0))