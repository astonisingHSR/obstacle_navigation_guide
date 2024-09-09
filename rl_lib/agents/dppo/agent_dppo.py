#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：agent_dppo.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/9 下午8:05 
'''
import numpy as np
import torch
from torch.autograd import Variable

from rl_lib.agents.ppo.agent_mdr2 import Agent


class AgentDPPO(Agent):
    def __init__(
            self,
            policy,
            val_func,
            env,
            input_normalizer,
            logger,
            policy_episodes=20,
            gamma1=0.0,
            gamma2=9.995,
            lam=0.98,
            normalize_advantages=True,
            use_tdlam=False,
            use_timestep=False,
            monitor=None,
            animate=False,
    ):
        super(AgentDPPO, self).__init__(
            policy=policy,
            val_func=val_func,
            env=env,
            input_normalizer=input_normalizer,
            logger=logger,
            policy_episodes=policy_episodes,
            gamma1=gamma1,
            gamma2=gamma2,
            lam=lam,
            normalize_advantages=normalize_advantages,
            use_tdlam=use_tdlam,
            use_timestep=use_timestep,
            monitor=monitor,
            animate=animate,
        )