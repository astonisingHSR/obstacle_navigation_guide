#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：agent_jsrl.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/5 上午9:25 
'''
import numpy as np
from typing import Tuple

from rl_lib.agents.ppo.agent_mdr2 import Agent


class AgentJSRL(Agent):
    def __init__(self,
                 guide_policy,
                 guide_policy_input_normalizer,
                 max_horizon_steps,
                 horizon_factor_annealing_steps,
                 horizon_update_reward_threshold,
                 policy,
                 val_func,
                 env,
                 input_normalizer,
                 logger,
                 policy_episodes=20,
                 policy_steps=10,
                 gamma1=0.0,
                 gamma2=9.995,
                 lam=0.98,
                 checkpoint_interval=-1,
                 normalize_advantages=True,
                 use_tdlam=False,
                 use_timestep=False,
                 monitor=None,
                 animate=False,
                 ):
        self.guide_policy = guide_policy
        self.guide_policy_input_normalizer = guide_policy_input_normalizer
        self.max_horizon_steps = max_horizon_steps
        self.horizon_factor = 1.0
        self.horizon_factor_annealing_steps = horizon_factor_annealing_steps
        self.horizon_update_reward_threshold = horizon_update_reward_threshold
        self.collected_rewards_bonus = []
        self.best_moving_mean_bonus = None

        super(AgentJSRL, self).__init__(policy, val_func, env, input_normalizer, logger, policy_episodes, policy_steps,
                                        gamma1, gamma2, lam, checkpoint_interval, normalize_advantages, use_tdlam,
                                        use_timestep, monitor, animate)

    def run_episode(self, optimal: bool = False):
        """

        Returns: 4-tuple of NumPy arrays
            observes: shape = (episode len, obs_dim)
            actions: shape = (episode len, act_dim)
            rewards: shape = (episode len,)
            unscaled_obs: useful for training scaler, shape = (episode len, obs_dim)
        """
        sampled_data = False
        while not sampled_data:
            guide_horizon_steps = int(np.random.uniform(0, self.max_horizon_steps * self.horizon_factor))
            obs, _ = self.env.reset()
            observes, actions, rewards1, rewards2, unscaled_obs = [], [], [], [], []
            done = False
            steps = 0
            reward_bonus = 0.0
            try:
                guide_policy_hidden = self.guide_policy.init_hidden()
            except AttributeError:
                guide_policy_hidden = None

            while not done:
                if self.animate:
                    self.env.render()
                obs = obs.astype(np.float64).reshape((1, -1))
                if steps < guide_horizon_steps:
                    obs = self.guide_policy_input_normalizer.apply(obs)
                    action, env_action, guide_policy_hidden = self.guide_policy.sample(obs, guide_policy_hidden)
                else:
                    unscaled_obs.append(obs.copy())
                    if self.input_normalizer is not None:
                        obs = self.input_normalizer.apply(obs)
                    observes.append(obs)

                    action, env_action, self.hidden_states = self.policy.sample(obs, self.hidden_states)  # .reshape((1,
                    # -1)).astype(np.float64) #[:,0:-1])
                    actions.append(action)

                obs, reward, done, reward_info = self.env.step(env_action)
                reward1 = reward[0]
                reward2 = reward[1]
                if not isinstance(reward1, float):
                    reward1 = reward1.asscalar()
                if not isinstance(reward1, float):
                    reward2 = reward2.asscalar()
                reward_bonus += reward2
                if steps >= guide_horizon_steps:
                    # 只保留探索策略采集数据
                    rewards1.append(reward1)
                    rewards2.append(reward2)
                steps += 1  # increment steps

            if len(observes) > 0:
                sampled_data = True
                self.collected_rewards_bonus.append(reward_bonus)
                # logger.log({'Score': sum_rewards})
                return (np.concatenate(observes), np.concatenate(actions), np.array(rewards1, dtype=np.float64),
                        np.array(rewards2, dtype=np.float64), np.concatenate(unscaled_obs))

    def update_horizon_factor(self):
        self.horizon_factor = max(self.horizon_factor - self.horizon_factor_annealing_steps, 0.0)

    def _after_run_policy(self, episode, trajectories):
        # servo horizon factor
        if self.best_moving_mean_bonus is None:
            self.best_moving_mean_bonus = np.mean(self.collected_rewards_bonus)
            self.collected_rewards_bonus = []
        else:
            moving_mean_reward = np.mean(self.collected_rewards_bonus)
            if moving_mean_reward >= self.best_moving_mean_bonus + self.horizon_update_reward_threshold:
                self.update_horizon_factor()
                self.best_moving_mean_reward = moving_mean_reward
            self.collected_rewards_bonus = []

        # log the reward bonus
        # self.logger.log({'_MeanBonusReward': np.mean([t['rewards2'].sum() for t in trajectories])})
