#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：policy_jsrl.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/5 下午4:23 
'''
import numpy as np
from rl_lib.agents.ppo.policy_pt import Policy


class PolicyJsrl(Policy):
    def __init__(
            self,
            obs_dim,
            act_dim,
            guide_policy,
            max_horizon_steps,
            horizon_annealing_steps=0.01,
            actions_per_dim=3,
            kl_targ=0.001,
            epochs=20,
            discretize=False,
            device='cpu',
            network_scale=10,
            test_mode=False,
            shuffle=True,
            use_rnn=False,
            entropy_coeff=0.0,
            servo_kl=False,
            beta=0.1
    ):
        self.guide_policy = guide_policy
        self.max_horizon_steps = max_horizon_steps
        self.horizon_annealing_steps = horizon_annealing_steps
        self.horizon_factor = 1.0
        self.horizon = int(np.random.uniform(0, self.max_horizon_steps * self.horizon_factor))

        super(PolicyJsrl, self).__init__(
            obs_dim=obs_dim,
            act_dim=act_dim,
            actions_per_dim=actions_per_dim,
            kl_targ=kl_targ,
            epochs=epochs,
            discretize=discretize,
            device=device,
            network_scale=network_scale,
            test_mode=test_mode,
            shuffle=shuffle,
            use_rnn=use_rnn,
            entropy_coeff=entropy_coeff,
            servo_kl=servo_kl,
            beta=beta
        )

    def sample(self, obs, steps: int = None, hxs=None):
        """Draw sample from policy distribution"""
        if steps is None:
            steps = self.max_horizon_steps

        if steps <= self.horizon:
            action, env_action, hxs = self.guide_policy.sample(obs, steps)
        else:
            deterministic_action, log_vars, hxs = self.policy_net.predict(obs, hxs)

            if self.test_mode:
                action = deterministic_action
            else:
                # print('log_vars: ',log_vars)
                sd = np.exp(log_vars / 2.0)
                # print('sd: ', sd)
                action = deterministic_action + np.random.normal(scale=sd)

            if self.discretize:
                idx = self.action_converter.action2idx(action[0])
                discrete_action = self.action_converter.idx2action(idx)
                env_action = discrete_action
            else:
                env_action = action
            # print('env act: ',env_action)
        return action, env_action, hxs

    def update_horizon_factor(self):
        self.horizon_factor = max(self.horizon_factor - self.horizon_annealing_steps, 0.0)

    def sample_horizon(self):
        self.horizon = int(np.random.uniform(0, self.max_horizon_steps * self.horizon_factor))
