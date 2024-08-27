#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：obstacle_navigation_guide
@File    ：policy_dict.py
@IDE     ：PyCharm
@Author  ：HongShaoRou
@Date    ：2024/8/25 下午1:50
"""
"""
    Implements PPO

    PPO: https://arxiv.org/abs/1707.06347
    Modified from policy Written by Patrick Coady (pat-coady.github.io) to implement
    latest version of PPO with pessimistic ratio clipping and deal with Dict observations.

    o Has an option to servo both the learning rate and the clip_param to keep KL 
      within  a specified range. This helps on some control tasks
      (i.e., Mujoco Humanid-v2)

    o Uses approximate KL 

    o Models distribution of actions as a Gaussian with variance not conditioned on state

    o Has option to discretize sampled actions

"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rl_lib.utils.utils import Action_converter
from rl_lib.agents.ppo.attn import FixedLengthOutputModule
import rl_lib.utils.utils as utils
import sklearn.utils



class PolicyDict(object):
    """ NN-based policy approximation """

    def __init__(self, observation_space, act_dim, num_heads=1, actions_per_dim=3, kl_targ=0.001, epochs=20, discretize=False, device='cpu',
                 network_scale=10, test_mode=False, shuffle=True, use_rnn=False,
                 entropy_coeff=0.0, servo_kl=False, beta=0.1):
        """
        Args:
            observation_space:      observation space (gym.spaces.Dict)
            act_dim:                num action dimensions (int)
            actions_per_dim:        used when discretizing action space
            num_heads:              number of attention heads
            kl_targ:                target KL divergence between pi_old and pi_new
            epochs:                 number of epochs per update
            discretize:             boolean, True discretizes action space
            network_scale:          NN input layer is of dim <input_network_scale> * obs_dim
            test_mode:              boolean, True removes all exploration noise
            shuffle:                boolean, shuffles data each epoch
            entropy_coeff:          adds a loss term that encourages exploration.  This almost always makes things
                                    worse for control tasks
            servo_kl:               boolean:  set False to not servo beta to KL, which is original PPO implementation
            beta:                   clipping parameter for pessimistic loss ratio

        """
        print('PPO Policy pytorch')
        self.servo_kl = servo_kl
        self.network_scale = network_scale
        self.num_heads = num_heads
        self.test_mode = test_mode
        self.entropy_coeff = entropy_coeff
        self.discretize = discretize
        self.shuffle = shuffle
        self.actions_per_dim = actions_per_dim
        self.kl_stat = None
        self.entropy_stat = None
        self.kl_targ = kl_targ
        self.epochs = epochs
        self.lr_multiplier = 1.0  # dynamically adjust lr when D_KL out of control
        self.observation_space = observation_space
        self.act_dim = act_dim
        self.max_beta = 0.5
        self.min_beta = 0.01
        self.beta = beta
        if self.discretize:
            self.action_converter = Action_converter(act_dim, actions_per_dim)

        self.policy_net = PolicyNetDict(
            observation_space=observation_space,
            act_dim=act_dim,
            network_scale=network_scale,
            num_heads=num_heads,
            use_rnn=use_rnn,
            device=device
        )
        self.is_recurrent = use_rnn
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), self.policy_net.lr)
        print('Actor Test Mode: ', self.test_mode)
        print('clip param: ', self.beta)

    def _kl_entropy(self, logp, old_logp, log_vars):
        """

        https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Kullback.E2.80.93Leibler_divergence
        https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Entropy
        """

        kl = 0.5 * np.mean((logp - old_logp) ** 2)

        entropy = 0.5 * (self.act_dim * (np.log(2 * np.pi) + 1) +
                         np.sum(log_vars))

        return kl, entropy

    def sample(self, obs, hxs=None, masks=None):
        """Draw sample from policy distribution"""

        deterministic_action, log_vars, hxs = self.policy_net.predict(obs, hxs, masks)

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

    def update(self, observes, actions, advantages, masks, logger):
        """ Update policy based on observations, actions and advantages

        Args:
            observes: observations, shape = (N, obs_dim)
            actions: actions, shape = (N, act_dim)
            advantages: advantages, shape = (N,)
            logger: Logger object, see utils.py
        """

        actions_t = torch.from_numpy(actions).float().to(self.policy_net.device)
        # advantages_t = torch.from_numpy(advantages).float()

        with torch.no_grad():
            means, logvars, _ = self.policy_net.forward(obs=observes, mask=masks)
        old_logp, _ = self.calc_logp(actions_t, means, logvars)
        old_logp_np = old_logp.detach().cpu().numpy()
        loss, kl, entropy = 0, 0, 0

        for e in range(self.epochs):
            # FIXME: shuffle should be different for use_rnn=True
            # if self.shuffle:
            #     observes, actions, advantages, old_logp_np = sklearn.utils.shuffle(observes, actions, advantages,
            #                                                                        old_logp_np)

            actions_t = torch.from_numpy(actions).float().to(self.policy_net.device)

            self.optimizer.zero_grad()
            means, log_vars_tmp, _ = self.policy_net.forward(obs=observes, mask=masks)
            logp, log_vars = self.calc_logp(actions_t, means, log_vars_tmp)
            loss = self.calc_loss(logp, torch.from_numpy(old_logp_np).float().to(self.policy_net.device),
                                  torch.from_numpy(advantages).float().to(self.policy_net.device))
            loss.backward()
            self.optimizer.step()

            self.log_vars_np = log_vars.detach().cpu().numpy()
            kl, entropy = self._kl_entropy(logp.detach().cpu().numpy(), old_logp_np, self.log_vars_np)

            if kl > 4.0 * self.kl_targ and self.servo_kl:
                print(' *** BROKE ***')
                break

        if self.servo_kl:
            self.adjust_beta(kl)
        for g in self.optimizer.param_groups:
            g['lr'] = self.policy_net.lr * self.lr_multiplier

        print('kl = ', kl, ' beta = ', self.beta, ' lr_mult = ', self.lr_multiplier)
        self.kl_stat = kl
        self.entropy_stat = entropy
        var_monitor = np.exp(self.log_vars_np / 2.0)
        print('var: ', var_monitor),
        logger.log({'PolicyLoss': loss.item(),
                    'PolicyEntropy': entropy,
                    'KL': kl,
                    'Beta': self.beta,
                    'Variance': np.max(var_monitor),
                    'lr_multiplier': self.lr_multiplier})

    def adjust_beta(self, kl):
        if kl < self.kl_targ / 2:
            self.beta = np.minimum(self.max_beta, 1.5 * self.beta)  # max clip beta
            # print('too low')
            if self.beta > (self.max_beta / 2) and self.lr_multiplier < 10:
                self.lr_multiplier *= 1.5
        elif kl > self.kl_targ * 2:
            # print('too high')
            self.beta = np.maximum(self.min_beta, self.beta / 1.5)  # min clip beta
            if self.beta <= (2 * self.min_beta) and self.lr_multiplier > 0.1:
                self.lr_multiplier /= 1.5

    def calc_loss(self, logp, old_logp, advantages, beta=None):
        if beta is None:
            beta = self.beta
        ratio = torch.exp(logp - old_logp)
        surr1 = advantages * ratio
        surr2 = advantages * torch.clamp(ratio, 1.0 - beta, 1.0 + beta)

        loss = -torch.mean(torch.min(surr1, surr2))
        return loss

    def calc_logp(self, act, means, log_vars):
        log_vars = torch.sum(log_vars, 0) - 1.0
        logp1 = -0.5 * torch.sum(log_vars)
        diff = act - means
        logp2 = -0.5 * torch.sum(torch.mul(diff, diff) / torch.exp(log_vars), 1)
        logp3 = -0.5 * np.log(2.0 * np.pi) * self.act_dim
        logp = logp1 + logp2 + logp3
        return logp, log_vars

    def init_hidden(self, batch_size=1):
        return self.policy_net.init_hidden(batch_size)


def weights_init(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.normal_(m.weight.data, std=1 / np.sqrt(m.weight.data.size()[1]))


class PolicyNetDict(nn.Module):
    def __init__(self, observation_space, act_dim, network_scale, num_heads=1, use_rnn=False, device=torch.device('cpu')):
        super(PolicyNetDict, self).__init__()
        state_dim = observation_space.spaces["state"].shape[0]
        obstacle_info_shape = observation_space.spaces["obstacles"].shape  # (num_obstacles, Dim_obstacle)
        self.att_max_seq_length = obstacle_info_shape[0]
        self.input_dim_before_attn = obstacle_info_shape[1]
        self.att_input_dim = 64

        hid1_size_state = state_dim * network_scale
        hid1_size_obstacle = obstacle_info_shape[1] * network_scale
        hid1_size = hid1_size_state + hid1_size_obstacle

        hid3_size = act_dim * network_scale
        hid2_size = int(np.sqrt(hid1_size * hid3_size))
        self.is_recurrent = use_rnn
        self.lr = 9e-4 / np.sqrt(hid2_size)
        # state branch
        self.fc1 = nn.Linear(state_dim, hid1_size_state)

        # obstacles branch
        self.fc1_obstacles = nn.Linear(obstacle_info_shape[1], self.att_input_dim)
        self.attn = FixedLengthOutputModule(
            d_model=self.att_input_dim,
            num_heads=num_heads,
            output_dim=hid1_size_obstacle
        )

        if use_rnn:
            self.rnn = nn.GRU(input_size=hid1_size, hidden_size=hid2_size, num_layers=1)
            for name, param in self.rnn.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)
        else:
            self.fc2 = nn.Linear(hid1_size, hid2_size)

        self.fc3 = nn.Linear(hid2_size, hid3_size)
        self.fc4 = nn.Linear(hid3_size, act_dim)
        self.apply(weights_init)

        logvar_speed = (10 * hid3_size) // 48
        self.log_vars = nn.Parameter(torch.zeros(logvar_speed, act_dim))
        self.device = device
        self.to(device)

    def init_hidden(self, batch_size=1):
        if self.is_recurrent:
            return torch.zeros(1, batch_size, self.rnn.hidden_size).to(self.device)
        else:
            return None

    def forward(self, obs, hxs=None, mask=None):
        state = torch.from_numpy(obs["state"]).float().to(self.device)
        obstacles = torch.from_numpy(obs["obstacles"]).float().to(self.device)
        if len(obstacles.shape) == 2:
            obstacles = obstacles.unsqueeze(0)
        if len(state.shape) == 1:
            state = state.unsqueeze(0)

        if hxs is not None:
            hxs = hxs.to(self.device)

        if mask is not None:
            mask = mask.to(self.device)

        # state branch
        x_state = torch.tanh(self.fc1(state))

        # obstacles branch
        x_obstacles = torch.tanh(self.fc1_obstacles(obstacles))
        x_obstacles = self.attn(x_obstacles, x_obstacles, x_obstacles, mask=mask)

        # concatenate state and obstacles
        x = torch.cat((x_state, x_obstacles), dim=1)

        if self.is_recurrent:
            self.rnn.flatten_parameters()
            x = x.view(x.size(0), 1, -1)
            if hxs is None:
                x, hxs = self.rnn(x)
            else:
                x, hxs = self.rnn(x, hxs)
            x = x.view(x.size(0), -1)
        else:
            x = torch.tanh(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        x = self.fc4(x)
        return x, self.log_vars, hxs

    def predict(self, x, hxs=None, mask=None, return_tensor=False):
        with torch.no_grad():
            if return_tensor:
                y, log_vars, hxs = self.forward(x, hxs, mask)
                log_vars = torch.sum(log_vars, 0) - 1.0
            else:
                y, log_vars, hxs = self.forward(x, hxs, mask)
                log_vars = (torch.sum(log_vars, 0) - 1.0).cpu().numpy()
                y = y.cpu().numpy()
        return y, log_vars, hxs
