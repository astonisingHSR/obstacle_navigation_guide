#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：demo_mp_logger.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/9 下午9:27 
'''

"""-----this is a demo to verify the mp_logger is whether working or not.-----"""

from rl_lib.agents.dppo.mp_utils import MPLogger

if __name__ == '__main__':
    mp_logger = MPLogger()
