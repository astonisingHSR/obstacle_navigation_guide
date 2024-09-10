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
import torch.multiprocessing as mp


def log_data(mp_logger, data):
    mp_logger.log(data)


if __name__ == '__main__':
    mp_logger = MPLogger()
    reward_data = {"_Episode": 1, "_MeanReward": 0, "_StdReward": 0, "_MinReward": 0}
    NUM_WORKERS = 4
    processes = []
    for i in range(NUM_WORKERS):
        reward_data.update({"WorkerID": i})
        to_log_data = reward_data.copy()
        p = mp.Process(target=log_data, args=(mp_logger, to_log_data))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    mp_logger.write()
