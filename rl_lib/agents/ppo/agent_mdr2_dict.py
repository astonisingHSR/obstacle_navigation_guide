#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：obstacle_navigation_guide 
@File    ：agent_mdr2_dict.py
@IDE     ：PyCharm 
@Author  ：hong shao rou
@Date    ：2024/8/25 19:47 
"""
from rl_lib.utils.utils import Logger
import scipy.signal
import signal
import numpy as np
import os
import pickle
import torch

"""

    Adapted from code written by Patrick Coady (pat-coady.github.io)

"""


class AgentDict(object):
    def __init__(self,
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
        self.env = env
        self.monitor = monitor
        self.policy_steps = policy_steps
        self.logger = logger
        self.use_tdlam = use_tdlam
        self.use_timestep = use_timestep
        self.policy = policy
        self.val_func = val_func
        self.input_normalizer = input_normalizer
        self.policy_episodes = policy_episodes
        self.animate = animate
        self.normalize_advantages = normalize_advantages
        self.gamma1 = gamma1
        self.gamma2 = gamma2

        self.lam = lam
        self.global_steps = 0
        self.current_epoch = 0
        self.checkpoint_interval = checkpoint_interval
        self.total_epochs = 0
        self.resume_episodes = 0

        self.observes_keys = self.env.observation_space.spaces.keys()

        if self.policy.is_recurrent:
            self.hidden_states = self.policy.init_hidden()

        """ 
            Args:
                policy:                 policy object with update() and sample() methods
                val_func:               value function object with fit() and predict() methods
                env:                    environment
                input_normalizer:       scaler object with apply(), reverse(), and update() methods
                logger:                 Logger object

                policy_episodes:        number of episodes collected before update
                policy_steps:           minimum number of steps before update
                    (will update when either episodes > policy_episodes or steps > policy_steps)

                gamma:                  discount rate
                lam:                    lambda for GAE calculation
                normalize_advantages:   boolean, normalizes advantages if True
                use_tdlam:              boolean, True uses TD lambda target for value function, else Monte Carlo 
                use_timestep:           boolean, True enables time step feature which sometimes works better than a 
                                        low discount rate for continuing tasks with per-step rewards (like Mujoco envs)
                monitor:                A monitor object like RL_stats to plot interesting stats as learning progresses
                                        Monitor object implements update_episode() and show() methods 
                animate:                boolean, True uses env.render() method to animate episode
        """

    def run_episode(self):
        """

        Returns: 4-tuple of NumPy arrays
            observes: shape = (episode len, obs_dim)
            actions: shape = (episode len, act_dim)
            rewards: shape = (episode len,)
            unscaled_obs: useful for training scaler, shape = (episode len, obs_dim)
        """
        obs, _ = self.env.reset()
        mask = self.env.get_mask(batch_size=1, num_heads=self.policy.num_heads)
        observes, actions, rewards1, rewards2, unscaled_obs, masks = [], [], [], [], [], []
        done = False
        step = 0.0

        while not done:
            if self.animate:
                self.env.render()
            obs = {k: np.expand_dims(v, axis=0).astype(np.float64) for k, v in obs.items()}
            unscaled_obs.append(obs.copy())

            if self.input_normalizer is not None:
                obs = self.input_normalizer.apply(obs)
            if self.use_timestep:
                obs["state"] = np.append(obs["state"], [[step]], axis=1)  # add time step feature

            observes.append(obs)
            masks.append(mask)
            action, env_action, self.hidden_states = self.policy.sample(
                obs=obs,
                hxs=self.hidden_states,
                masks=mask
            )  # .reshape((1, -1)).astype(np.float64) #[:,0:-1])
            actions.append(action)
            obs, reward, done, reward_info = self.env.step(env_action)
            mask = self.env.get_mask(batch_size=1, num_heads=self.policy.num_heads)
            reward1 = reward[0]
            reward2 = reward[1]
            if not isinstance(reward1, float):
                reward1 = reward1.item()
            if not isinstance(reward1, float):
                reward2 = reward2.item()
            rewards1.append(reward1)
            rewards2.append(reward2)
            step += 1e-1  # increment time step feature
        # logger.log({'Score': sum_rewards})

        observes_cat = {k: np.concatenate([o[k] for o in observes], axis=0) for k in self.observes_keys}
        unscaled_obs_cat = {k: np.concatenate([o[k] for o in unscaled_obs], axis=0) for k in self.observes_keys}
        masks = torch.cat(masks, dim=0)

        return (observes_cat, np.concatenate(actions), np.array(rewards1, dtype=np.float64),
                np.array(rewards2, dtype=np.float64), unscaled_obs_cat, masks)

    def run_policy(self, episode_cnt, warmup=False):
        """ Run policy and collect data for a minimum of min_steps and min_episodes
        Args:
            episode_cnt: current episode number, used for logging stats
            warmup: boolean, True if this is a warmup run (no updates)

        Returns: list of trajectory dictionaries, list length = number of episodes
            'observes' : NumPy array of states from episode
            'actions' : NumPy array of actions from episode
            'rewards' : NumPy array of (un-discounted) rewards from episode
            'unscaled_obs' : NumPy array of (un-discounted) rewards from episode

        """
        total_steps = 0
        e_cnt = 0
        trajectories = []
        # for e in range(self.policy_episodes):
        self.hidden_states = self.policy.init_hidden()
        while e_cnt <= self.policy_episodes:
            observes, actions, rewards1, rewards2, unscaled_obs, masks = self.run_episode()
            if self.monitor is not None and not warmup:
                self.monitor.update_episode(np.sum(rewards1) + np.sum(rewards2), observes["state"].shape[0])
            total_steps += observes["state"].shape[0]
            trajectory = {'observes': observes,
                          'actions': actions,
                          'rewards1': rewards1,
                          'rewards2': rewards2,
                          'unscaled_obs': unscaled_obs,
                          "masks": masks}
            trajectories.append(trajectory)
            e_cnt += 1
        unscaled = {k: np.concatenate([t['unscaled_obs'][k] for t in trajectories], axis=0) for k in self.observes_keys}
        if self.input_normalizer is not None:
            self.input_normalizer.update(unscaled)  # update running statistics for scaling observations
            for key in self.observes_keys:
                print(key + ' means: ', self.input_normalizer.stats[key].means)
                print(key + ' vars: ', self.input_normalizer.stats[key].vars)

        self.add_value(trajectories)  # add estimated values to episodes
        self.add_disc_sum_rew(trajectories, self.gamma1, self.gamma2)  # calculated discounted sum of Rs
        self.add_gae(trajectories, self.gamma1, self.gamma2, self.lam)  # calculate advantage
        # concatenate all episodes into single NumPy arrays
        observes, actions, advantages, disc_sum_rew, masks = self.build_train_set(trajectories)

        if not warmup:
            self.policy.update(
                observes=observes,
                actions=actions,
                advantages=advantages,
                masks=masks,
                logger=self.logger
            )  # update policy
            self.val_func.fit(
                observes=observes,
                y=disc_sum_rew,
                masks=masks,
                logger=self.logger
            )  # update value function
            self.log_batch_stats(observes, actions, advantages, disc_sum_rew, episode_cnt)
            self.global_steps += total_steps
            self.logger.log({'_MeanReward': np.mean([t['rewards1'].sum() + t['rewards2'].sum() for t in trajectories]),
                             '_StdReward': np.std([t['rewards1'].sum() + t['rewards2'].sum() for t in trajectories]),
                             '_MinReward': np.min([t['rewards1'].sum() + t['rewards2'].sum() for t in trajectories]),
                             'Steps': total_steps,
                             'TotalSteps': self.global_steps})
            if self.monitor is not None:
                self.monitor.show()
        return trajectories

    def train(self, train_episodes, checkpoint_save_path: str = None):
        if self.resume_episodes == 0:
            _ = self.run_policy(-1, warmup=True)
            print('*** SCALER WARMUP COMPLETE *** ')
            for key in self.observes_keys:
                print(np.sqrt(self.input_normalizer.stats[key].vars))
        episode = 0

        self.total_epochs = train_episodes // self.policy_episodes + 1
        while episode < train_episodes:
            trajectories = self.run_policy(episode + self.resume_episodes)
            self.logger.write(display=True)
            episode += len(trajectories)
            self.current_epoch += 1
            if self.checkpoint_interval > 0 and (self.current_epoch + 1) % self.checkpoint_interval == 0:
                self.save_checkpoint(checkpoint_save_path)

    def discount(self, x, gamma=None):
        """ Calculate discounted forward sum of a sequence at each point """
        if gamma is None:
            gamma = self.gamma1
        return scipy.signal.lfilter([1.0], [1.0, -gamma], x[::-1])[::-1]

    def add_disc_sum_rew(self, trajectories, gamma1, gamma2):
        """ Adds discounted sum of rewards to all time steps of all trajectories

        Args:
            trajectories: as returned by run_policy()
            gamma1: discount
            gamma2: discount

        Returns:
            None (mutates trajectories dictionary to add 'disc_sum_rew')
        """
        for trajectory in trajectories:
            if gamma1 < 0.999:  # don't scale for gamma ~= 1
                rewards1 = trajectory['rewards1'] * (1 - gamma1)
            else:
                rewards1 = trajectory['rewards1']

            if gamma2 < 0.999:  # don't scale for gamma ~= 1
                rewards2 = trajectory['rewards2'] * (1 - gamma2)
            else:
                rewards2 = trajectory['rewards2']

            disc_sum_rew1 = self.discount(rewards1, gamma1)
            disc_sum_rew2 = self.discount(rewards2, gamma2)

            trajectory['disc_sum_rew'] = disc_sum_rew1 + disc_sum_rew2

    def add_value(self, trajectories):
        """ Adds estimated value to all time steps of all trajectories

        Args:
            trajectories: as returned by run_policy()

        Returns:
            None (mutates trajectories dictionary to add 'values')
        """
        if self.val_func.is_recurrent:
            vf_hidden = self.val_func.init_hidden()
        else:
            vf_hidden = None
        for trajectory in trajectories:
            observes = trajectory['observes']  # (episode len, obs_dim)
            masks = trajectory['masks']
            values, vf_hidden = self.val_func.predict(x=observes, hidden=vf_hidden, mask=masks)
            trajectory['values'] = values

    def add_gae(self, trajectories, gamma1, gamma2, lam):
        """ Add generalized advantage estimator.
        https://arxiv.org/pdf/1506.02438.pdf

        Args:
            trajectories: as returned by run_policy(), must include 'values'
                key from add_value().
            gamma1: reward discount
            gamma2: reward
            lam: lambda (see paper).
                lam=0 : use TD residuals
                lam=1 : A =  Sum Discounted Rewards - V_hat(s)

        Returns:
            None (mutates trajectories dictionary to add 'advantages')
        """
        for trajectory in trajectories:
            advantages = trajectory['disc_sum_rew'] - trajectory['values']
            trajectory['advantages'] = advantages

    def build_train_set(self, trajectories):
        """
        Args:
            trajectories: trajectories after processing by add_disc_sum_rew(),
                add_value(), and add_gae()

        Returns: 5-tuple of NumPy arrays
            observes: shape = (N, obs_dim)
            actions: shape = (N, act_dim)
            advantages: shape = (N,)
            disc_sum_rew: shape = (N,)
            masks: shape = (N, num_heads, L, L)
        """
        observes = {key: np.concatenate([t['observes'][key] for t in trajectories], axis=0) for key in
                    self.observes_keys}
        actions = np.concatenate([t['actions'] for t in trajectories])
        disc_sum_rew = np.concatenate([t['disc_sum_rew'] for t in trajectories])
        advantages = np.concatenate([t['advantages'] for t in trajectories])
        masks = torch.cat([t['masks'] for t in trajectories], dim=0)
        # normalize advantages
        if self.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        else:
            advantages = advantages - advantages.mean()

        return observes, actions, advantages, disc_sum_rew, masks

    def log_batch_stats(self, observes, actions, advantages, disc_sum_rew, episode):
        """ Log various batch statistics """
        if isinstance(observes, dict):
            self.logger.log(
                {
                    # '_mean_obs': np.mean(observes),
                    # '_min_obs': np.min(observes),
                    # '_max_obs': np.max(observes),
                    # '_std_obs': np.mean(np.var(observes, axis=0)),
                    '_mean_act': np.mean(actions),
                    '_min_act': np.min(actions),
                    '_max_act': np.max(actions),
                    '_std_act': np.mean(np.var(actions, axis=0)),
                    '_mean_adv': np.mean(advantages),
                    '_min_adv': np.min(advantages),
                    '_max_adv': np.max(advantages),
                    '_std_adv': np.var(advantages),
                    '_mean_discrew': np.mean(disc_sum_rew),
                    '_min_discrew': np.min(disc_sum_rew),
                    '_max_discrew': np.max(disc_sum_rew),
                    '_std_discrew': np.var(disc_sum_rew),
                    '_Episode': episode
                }
            )
        else:
            self.logger.log(
                {
                    '_mean_obs': np.mean(observes),
                    '_min_obs': np.min(observes),
                    '_max_obs': np.max(observes),
                    '_std_obs': np.mean(np.var(observes, axis=0)),
                    '_mean_act': np.mean(actions),
                    '_min_act': np.min(actions),
                    '_max_act': np.max(actions),
                    '_std_act': np.mean(np.var(actions, axis=0)),
                    '_mean_adv': np.mean(advantages),
                    '_min_adv': np.min(advantages),
                    '_max_adv': np.max(advantages),
                    '_std_adv': np.var(advantages),
                    '_mean_discrew': np.mean(disc_sum_rew),
                    '_min_discrew': np.min(disc_sum_rew),
                    '_max_discrew': np.max(disc_sum_rew),
                    '_std_discrew': np.var(disc_sum_rew),
                    '_Episode': episode
                }
            )

    def save(self, save_path):
        """
        Save agent parameters to file
        :param save_path:
        :return:
        """
        # save policy and value function
        policy_save_name = os.path.join(save_path, 'policy.pkl')
        torch.save(
            {
                "policy_net": self.policy.policy_net.state_dict(),
                "optimizer": self.policy.optimizer.state_dict(),
            },
            policy_save_name
        )

        value_func_save_name = os.path.join(save_path, 'value_func.pkl')
        torch.save(
            {
                "value_net": self.val_func.vf_net.state_dict(),
                "optimizer": self.val_func.optimizer.state_dict(),
            },
            value_func_save_name
        )

        # save input normalizer
        if self.input_normalizer is not None:
            for key in self.observes_keys:
                with open(os.path.join(save_path, key+'_scaler.pkl'), 'wb') as f:
                    pickle.dump(self.input_normalizer.stats[key], f, pickle.HIGHEST_PROTOCOL)

        # save rl_stats history
        if self.monitor is not None:
            np.save(os.path.join(save_path, 'rl_stats.npy'), self.monitor.history)
            self.monitor.save_figures(save_path)

        if self.policy.is_recurrent:
            with open(os.path.join(save_path, 'hidden_states.pkl'), 'wb') as f:
                pickle.dump(self.hidden_states, f, pickle.HIGHEST_PROTOCOL)

    def save_checkpoint(self, save_path: str = None):
        """
        Save agent parameters to file
        :param save_path:
        :return:
        """
        # save policy and value function
        if save_path is None:
            pass
        else:
            save_path = os.path.join(save_path, f"epoch_{self.current_epoch}")
            if not os.path.exists(save_path):
                os.makedirs(save_path, exist_ok=True)
            self.save(save_path)
            self.monitor.save_figures(save_path)

    def load(self, save_path: str):
        # load policy and value function
        policy_save_name = os.path.join(save_path, 'policy.pkl')
        policy_data = torch.load(policy_save_name)
        self.policy.policy_net.load_state_dict(policy_data["policy_net"])
        self.policy.optimizer.load_state_dict(policy_data["optimizer"])

        value_func_save_name = os.path.join(save_path, 'value_func.pkl')
        value_func_data = torch.load(value_func_save_name)
        self.val_func.vf_net.load_state_dict(value_func_data["value_net"])
        self.val_func.optimizer.load_state_dict(value_func_data["optimizer"])

        # load input normalizer
        for key in self.observes_keys:
            if os.path.exists(os.path.join(save_path, key+'_scaler.pkl')):
                with open(os.path.join(save_path, key+'_scaler.pkl'), 'rb') as f:
                    self.input_normalizer.stats[key] = pickle.load(f)

        # load rl_stats history
        if os.path.exists(os.path.join(save_path, 'rl_stats.npy')):
            self.monitor.history = np.load(os.path.join(save_path, 'rl_stats.npy'), allow_pickle=True).item()
            self.resume_episodes = self.monitor.history['Episode'][-1]
            self.monitor.episode = self.resume_episodes


    def run_bc_policy(self):
        """
        Run behavior cloning policy and collect data for a minimum of min_steps and min_episodes
        """
        total_steps = 0
        e_cnt = 0
        expert_trajectories = []
        # for e in range(self.policy_episodes):
        self.hidden_states = self.policy.init_hidden()
        while e_cnt <= self.policy_episodes:
            observes, actions, rewards1, rewards2, unscaled_obs = self.run_episode(optimal=True)
            total_steps += observes.shape[0]
            expert_trajectory = {'observes': observes,
                                 'actions': actions,
                                 'rewards1': rewards1,
                                 'rewards2': rewards2,
                                 'unscaled_obs': unscaled_obs
                                 }
            expert_trajectories.append(expert_trajectory)
            e_cnt += 1

        # concatenate all episodes into single NumPy arrays
        unscaled = np.concatenate([t['unscaled_obs'] for t in expert_trajectories])
        if self.input_normalizer is not None:
            self.input_normalizer.update(unscaled)  # update running statistics for scaling observations
            print('means: ', self.input_normalizer.means)
            print('vars: ', self.input_normalizer.vars)
        self.add_disc_sum_rew(expert_trajectories, self.gamma1, self.gamma2)  # calculated discounted sum of Rs
        observes = np.concatenate([t['observes'] for t in expert_trajectories])
        actions = np.concatenate([t['actions'] for t in expert_trajectories])
        disc_sum_rew = np.concatenate([t['disc_sum_rew'] for t in expert_trajectories])

        self.policy.update_bc(observes, actions)  # update policy
        self.val_func.fit(observes, disc_sum_rew, self.logger, bc_update=True)  # update value function

        self.global_steps += total_steps
        return expert_trajectories
