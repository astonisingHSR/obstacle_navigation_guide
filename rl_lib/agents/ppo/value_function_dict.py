#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：value_function_dict.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/8/25 下午3:20 
'''
"""
State-Value Function

Modified from  code Written by Patrick Coady (pat-coady.github.io)
added option for value function clipping and dict observation space

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from rl_lib.agents.ppo.attn import FixedLengthOutputModule
from sklearn.utils import shuffle


class ValueFunctionDict(object):
    """ NN-based state-value function """

    def __init__(self, observation_space, epochs=20, clip_range=0.2, network_scale=10, num_heads=1, lr=None, use_rnn=False, device='cpu'):
        """
        Args:
            observation_space: dict of gym.spaces.Dict spaces
            network_scale:     NN input layer is of dim <input_network_scale> * obs_dim
            epochs:            number of epochs per update
            clip_range:        for limiting value function updates

        """
        self.clip_range = clip_range
        self.network_scale = network_scale
        self.exp_var_stat = None
        self.epochs = epochs
        self.replay_buffer_x = None
        self.replay_buffer_y = None
        self.observation_space = observation_space
        self.vf_net = VF_netDict(observation_space, network_scale, num_heads, use_rnn, device)
        self.is_recurrent = use_rnn
        self.optimizer = torch.optim.Adam(self.vf_net.parameters(), self.vf_net.lr)
        print('Value Function: clip_range = ', self.clip_range, ' network_scale = ', self.network_scale)

    def fit(self, observes, y, masks, logger):
        """ Fit model to current data batch + previous data batch

        Args:
            x: features
            y: target
            logger: logger to save training loss and % explained variance
        """
        print('FIT: ', np.max(np.abs(y)), np.mean(np.abs(y)))
        for key, value in observes.items():
            print(key + 'FIT: ', np.max(np.abs(value)), np.mean(np.abs(value)))
            print("where observes max: ", np.unravel_index(np.argmax(np.abs(value)), value.shape))

        len_x = observes['state'].shape[0]
        num_batches = max(len_x // 256, 1)
        batch_size = len_x // num_batches

        y_hat, _ = self.vf_net.predict(x=observes, mask=masks)  # check explained variance prior to update
        old_exp_var = 1 - np.var(y - y_hat) / np.var(y)
        # if self.replay_buffer_x is None:
        #     x_train, y_train = x, y
        # else:
        #     x_train = np.concatenate([x, self.replay_buffer_x])
        #     y_train = np.concatenate([y, self.replay_buffer_y])
        # self.replay_buffer_x = x
        # self.replay_buffer_y = y
        # old_vpred, _ = self.vf_net.predict(x_train)
        old_vpred, _ = self.vf_net.predict(x=observes, mask=masks)

        for e in range(self.epochs):
            if self.is_recurrent:
                hidden_state = self.vf_net.init_hidden()
                hidden_state.detach_()
            else:
                hidden_state = None
            # x_train, y_train, old_vpred = shuffle(x_train, y_train, old_vpred)
            for j in range(num_batches):
                self.optimizer.zero_grad()
                start = j * batch_size
                end = min((j + 1) * batch_size, len_x)
                if hidden_state is not None:
                    hidden_state.detach_()
                batch_x = {k: v[start:end, :] for k, v in observes.items()}
                vpred, hidden_state = self.vf_net.forward(obs=batch_x, hidden=hidden_state, mask=masks[start:end])
                loss = self.get_loss(vpred, torch.from_numpy(old_vpred[start:end]).float().to(self.vf_net.device),
                                     torch.from_numpy(y[start:end]).float().to(self.vf_net.device))
                # vpred, hidden_state = self.vf_net.forward(x_train[start:end, :], hidden_state)
                # loss = self.get_loss(vpred, torch.from_numpy(old_vpred[start:end]).float().to(self.vf_net.device),
                #                      torch.from_numpy(y_train[start:end]).float().to(self.vf_net.device))
                loss.backward()
                self.optimizer.step()

        y_hat, _ = self.predict(x=observes, mask=masks)
        ev_loss = np.mean(np.square(y_hat - y))  # explained variance after update
        exp_var = 1 - np.var(y - y_hat) / np.var(y)  # diagnose over-fitting of val func
        self.exp_var_stat = exp_var

        logger.log({'ValFuncLoss': ev_loss,
                    'ExplainedVarNew': exp_var,
                    'ExplainedVarOld': old_exp_var})

    def get_loss(self, pred, old_pred, targ):
        if self.clip_range is not None:
            vpred_clipped = old_pred + torch.clamp(pred - old_pred, -self.clip_range, self.clip_range)
            loss1 = (pred - targ).square()
            loss2 = (vpred_clipped - targ).square()
            # error1 = pred - targ
            # loss1 = torch.mul(error1, error1)
            # error2 = vpred_clipped - targ
            # loss2 = torch.mul(error2, error2)
            loss = 0.5 * torch.mean(torch.max(loss1, loss2))
        else:
            error = pred - targ
            loss = torch.mean(error, error)
        return loss

    def predict(self, x, hidden=None, mask=None):
        return self.vf_net.predict(x=x, hidden=hidden, mask=mask)

    def init_hidden(self, batch_size=1):
        return self.vf_net.init_hidden(batch_size)


def weights_init(m):
    if isinstance(m, nn.Linear):
        print('layer, size ', m, m.weight.data.size()[1])
        torch.nn.init.normal_(m.weight.data, std=1 / np.sqrt(m.weight.data.size()[1]))
        print('got it')


class VF_netDict(nn.Module):
    def __init__(self, observation_space, network_scale, num_heads=1, use_rnn=False, device=torch.device('cpu')):
        super(VF_netDict, self).__init__()

        state_dim = observation_space.spaces["state"].shape[0]
        obstacle_info_shape = observation_space.spaces["obstacles"].shape  # (num_obstacles, Dim_obstacle)
        self.att_max_seq_length = obstacle_info_shape[0]
        self.input_dim_before_attn = obstacle_info_shape[1]
        self.att_input_dim = 64

        hid1_size_state = state_dim * network_scale
        hid1_size_obstacle = obstacle_info_shape[1] * network_scale
        hid1_size = hid1_size_state + hid1_size_obstacle

        hid3_size = 5
        hid2_size = int(np.sqrt(hid1_size * hid3_size))
        self.is_recurrent = use_rnn
        self.lr = 1e-2 / np.sqrt(hid2_size)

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
        self.fc4 = nn.Linear(hid3_size, 1)
        self.apply(weights_init)
        self.device = device
        self.to(device)

    def forward(self, obs, hidden=None, mask=None):
        state = torch.from_numpy(obs["state"]).float().to(self.device)
        obstacles = torch.from_numpy(obs["obstacles"]).float().to(self.device)

        if hidden is not None:
            hxs = hidden.to(self.device)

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
            x, hidden = self.rnn(x.view(x.size(0), 1, -1), hidden)
            x = x.view(x.size(0), -1)
        else:
            x = torch.tanh(self.fc2(x))

        x = torch.tanh(self.fc3(x))
        x = self.fc4(x)
        return torch.squeeze(x), hidden

    def predict(self, x, hidden=None, mask=None, grad=False):
        if grad:
            y, hidden = self.forward(x, hidden, mask)
        else:
            with torch.no_grad():
                y, hidden = self.forward(x, hidden, mask)
                y = y.cpu().detach().numpy()
        return y, hidden

    def init_hidden(self, batch_size=1):
        if self.is_recurrent:
            return torch.zeros(1, batch_size, self.rnn.hidden_size).to(self.device)
        else:
            return None
