#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：mp_utils.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/9 下午8:15 
'''
import torch
import torch.multiprocessing as mp
import numpy as np


# This is from the https://github.com/alexis-jacq/Pytorch-DPPO/blob/master/utils.py#L9

# this is to make sure if the workers could pass gradient to the chief...
class TrafficLight:
    def __init__(self):
        self.val = mp.Value("b", False)
        self.lock = mp.Lock()

    def get(self):
        with self.lock:
            return self.val.value

    def switch(self):
        with self.lock:
            self.val.value = (not self.val.value)


# this is used to decide when the chief could update the network...
class Counter:
    def __init__(self):
        self.val = mp.Value("i", 0)
        self.lock = mp.Lock()

    def get(self):
        with self.lock:
            return self.val.value

    def increment(self):
        with self.lock:
            self.val.value += 1

    def reset(self):
        with self.lock:
            self.val.value = 0


# this is used to record the reward each worker achieved...
class RewardCounter:
    def __init__(self):
        self.val = mp.Value('f', 0)
        self.lock = mp.Lock()

    def add(self, reward):
        with self.lock:
            self.val.value += reward

    def get(self):
        with self.lock:
            return self.val.value

    def reset(self):
        with self.lock:
            self.val.value = 0


class MPLogger(object):
    """ Simple training logger: saves to file and optionally prints to stdout """

    def __init__(self):
        """
        Args:
        """
        self.lock = mp.Lock()
        self.write_header = True
        self.log_entry = mp.Manager().dict()

    def write(self, display=True):
        """ Write 1 log entry to file, and optionally to stdout
        Log fields preceded by '_' will not be printed to stdout

        Args:
            display: boolean, print to stdout
        """
        if display:
            log_data = dict(self.log_entry)
            self.disp(log_data)

    @staticmethod
    def disp(log):
        """Print metrics to stdout"""
        log_keys = [k for k in log.keys()]
        log_keys.sort()
        print('***** Episode {}, Mean R = {:.1f}  Std R = {:.1f}  Min R = {:.1f}'.format(log['_Episode'],
                                                                                         log['_MeanReward'],
                                                                                         log['_StdReward'],
                                                                                         log['_MinReward']))
        for key in log_keys:
            if key[0] != '_':  # don't display log items with leading '_'
                # print(key, log[key])
                print('{:s}: {:.3g}'.format(key, log[key]))
        print('\n')

    def log(self, items):
        """ Update fields in log (does not write to file, used to collect updates).

        Args:
            items: dictionary of items to update
        """
        with self.lock:
            self.log_entry.update(items)

    def close(self):
        pass


# this is used to accumulate the gradients
class Shared_grad_buffers:
    def __init__(self, models):
        self.lock = mp.Lock()
        self.grads = {}
        for name, p in models.named_parameters():
            self.grads[name + '_grad'] = torch.zeros(p.size()).share_memory_()

    def add_gradient(self, models):
        with self.lock:
            for name, p in models.named_parameters():
                self.grads[name + '_grad'] += p.grad.data

    def reset(self):
        with self.lock:
            for name, grad in self.grads.items():
                self.grads[name].fill_(0)


class MPScaler(object):
    """ Generate scale and offset based on running mean and stddev along axis=0

        offset = running mean
        scale = 1 / (stddev + 0.1) / 3 (i.e. 3x stddev = +/- 1.0)
    """

    def __init__(self, obs_dim):
        """
        Args:
            obs_dim: dimension of axis=1
        """
        self.lock = mp.Lock()
        self.shape = (obs_dim,)
        self._vars = mp.Array('f', [0.0] * obs_dim)
        self._means = mp.Array('f', [0.0] * obs_dim)
        self._m = mp.Value('i', 0)
        self.n = 0
        self.first_pass = True

    def update(self, x):
        """ Update running mean and variance (this is an exact method)
        Args:
            x: NumPy array, shape = (N, obs_dim)

        see: https://stats.stackexchange.com/questions/43159/how-to-calculate-pooled-
               variance-of-two-groups-given-known-group-variances-mean
        """
        with self.lock:
            if self.first_pass:
                self._means[:] = np.mean(x, axis=0)
                self._vars[:] = np.var(x, axis=0)
                self._m.value = x.shape[0]
                self.first_pass = False
            else:
                n = x.shape[0]
                new_data_var = np.var(x, axis=0)
                new_data_mean = np.mean(x, axis=0)
                new_data_mean_sq = np.square(new_data_mean)

                new_means = ((self.means * self.m) + (new_data_mean * n)) / (self.m + n)
                new_vars = (((self.m * (self.vars + np.square(self.means))) +
                              (n * (new_data_var + new_data_mean_sq))) / (self.m + n) -
                             np.square(new_means))
                self._vars[:] = np.maximum(0.0, new_vars)  # occasionally goes negative, clip
                self._means[:] = new_means
                # print('Scaler: ',self.means,np.sqrt(self.vars))
                self._m.value += n

    def apply(self, obs):
        """ returns 2-tuple: (scale, offset) """
        with self.lock:
            scale = 1 / (np.sqrt(self.vars) + 0.1) / 3
            return (obs - self.means) * scale

    def reverse(self, obs):
        with self.lock:
            scale = 1 / (np.sqrt(self.vars) + 0.1) / 3
            return obs / scale + self.means

    def scale_by_sd(self, obs):
        with self.lock:
            scale = 1 / (np.sqrt(self.vars) + 0.1) / 3
            return obs * scale

    @property
    def means(self):
        with self.lock:
            return np.frombuffer(self._means.get_obj(), dtype=np.float64).reshape(self.shape)

    @means.setter
    def means(self, value):
        with self.lock:
            if value.shape != self.shape:
                raise ValueError(f"Shape mismatch: expected {self.shape}, got {value.shape}")
            self._means[:] = value.flatten()

    @property
    def vars(self):
        with self.lock:
            return np.frombuffer(self._vars.get_obj(), dtype=np.float64).reshape(self.shape)

    @vars.setter
    def vars(self, value):
        with self.lock:
            if value.shape != self.shape:
                raise ValueError(f"Shape mismatch: expected {self.shape}, got {value.shape}")
            self._vars[:] = value.flatten()

    @property
    def m(self):
        with self.lock:
            return self._m.value

    @m.setter
    def m(self, value):
        with self.lock:
            self._m.value = value
