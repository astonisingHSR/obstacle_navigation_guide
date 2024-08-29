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
from shapely import LineString
from shapely.geometry import Point

obstacle1 = Point(np.array([1.0, 1.0])).buffer(1.0)
obstacle2 = Point(np.array([2.0, 1.0])).buffer(1.0)
line1 = LineString([Point(np.array([0.0, 0.0])), Point(np.array([1.0, 2.0]))])

print(obstacle1)
print(line1.coords)
print(line1.intersection(obstacle1))
print(Point().is_empty)