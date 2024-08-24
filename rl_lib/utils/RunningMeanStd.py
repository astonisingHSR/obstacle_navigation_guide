#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：obstacle_navigation_guide 
@File    ：RunningMeanStd.py
@IDE     ：PyCharm 
@Author  ：hong shao rou
@Date    ：2024/8/24 21:07 
"""
import numpy as np


class RunningMeanStd:
    # A simplified implementation of RunningMeanStd.
    def __init__(self, shape):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        new_count = tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count


class DictRunningMeanStd:
    def __init__(self, observation_space):
        self.keys = observation_space.keys()
        self.stats = {key: RunningMeanStd(observation_space[key].shape) for key in self.keys}

    def update(self, observation):
        for key, value in observation.items():
            if isinstance(value, np.ndarray):  # 确保value是numpy数组
                self.stats[key].update(value)
            else:
                raise ValueError(f"Unsupported type for key '{key}': Expected numpy array, got {type(value)}")

    def __call__(self, observation):
        return {key: (value - self.stats[key].mean) / np.sqrt(self.stats[key].var + 1e-8)
                for key, value in observation.items()}

    def inverse(self, normalized_observation):
        return {key: value * np.sqrt(self.stats[key].var + 1e-8) + self.stats[key].mean
                for key, value in normalized_observation.items()}


# 示例用法：
# 假设我们有一个字典观测空间
observation_space = {
    'position': (3,),
    'sequence': (5, 2)  # 假设序列长度为5，每个元素维度为2
}

# 创建 DictRunningMeanStd 实例
dict_rms = DictRunningMeanStd(observation_space)

# 假设我们有一些观测值
observation = {
    'position': np.array([1.0, 2.0, 3.0]),
    'sequence': np.random.rand(5, 2)  # 随机生成长度为5，每个元素维度为2的序列
}

# 更新统计数据
dict_rms.update(observation)

# 标准化观测值
normalized_observation = dict_rms(observation)

# 反标准化观测值
unnormalized_observation = dict_rms.inverse(normalized_observation)
