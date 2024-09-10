#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：demo_mp_scaler.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/10 上午8:22 
'''
import numpy as np

from rl_lib.agents.dppo.mp_utils import MPScaler
import torch.multiprocessing as mp


def scaler_obs(scaler, obs, id):
    scaler.update(obs)
    scaled_obs = scaler.apply(obs)
    print(f"Process {id} scaled obs: ")
    print(scaled_obs)


if __name__ == '__main__':
    shared_scaler = MPScaler(10)
    processes = []
    for i in range(4):
        obs = np.random.rand(2, 10)
        p = mp.Process(target=scaler_obs, args=(shared_scaler, obs, i))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print(shared_scaler.m)
    print(shared_scaler.means)
    print(shared_scaler.vars)
