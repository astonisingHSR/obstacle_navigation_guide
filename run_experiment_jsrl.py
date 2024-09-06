#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：obstacle_navigation_guide 
@File    ：run_experiment_jsrl.py
@IDE     ：PyCharm 
@Author  ：HongShaoRou
@Date    ：2024/9/6 上午11:04 
'''
import numpy as np
import os
import getpass
import datetime
import json
import torch
import argparse
import pickle

from envs.point_navigation import PointNavigationEnv
from rl_lib.agents.ppo.agent_jsrl import AgentJSRL
from rl_lib.agents.ppo.policy_pt import Policy
from rl_lib.agents.ppo.value_function_pt import ValueFunction
from rl_lib.utils.utils import Scaler, Logger
from rl_lib.utils.monitor import RL_stats

parser = argparse.ArgumentParser(description='Train guidance agent')

parser.add_argument('--seed', type=int, default=1111, help='random seed (default: 1111)')

parser.add_argument('--exp_name', type=str, default='demo', help='experiment name (default: runs_120km)')
parser.add_argument('--episodes_per_epoch', type=int, default=30, help='number of episodes per epoch (default: 20)')
parser.add_argument('--num_epochs', type=int, default=500, help='number of steps per epoch (default: 2)')
parser.add_argument('--checkpoint_interval', type=int, default=200, help='checkpoint interval (default: 200)')
parser.add_argument('--max_episode_steps', type=int, default=300, help='maximum episode steps (default: 300)')
parser.add_argument('--max_horizon_steps', type=int, default=200, help='maximum horizon steps (default: 200)')
parser.add_argument('--horizon_factor_annealing_steps', type=float, default=0.05, help='horizon factor annealing steps (default: 0.05)')
parser.add_argument('--horizon_update_reward_threshold', type=float, default=0.5, help='the horizon update reward threshold(default: 0.5)')

parser.add_argument('--use_rnn', action='store_true', help='whether to use rnn (default: False)')
parser.add_argument('--gamma1', type=float, default=0.95, help='discount factor (default: 0.95)')
parser.add_argument('--gamma2', type=float, default=0.995, help='discount factor (default: 0.995)')
parser.add_argument('--lam', type=float, default=0.98, help='lambda for GAE (default: 0.98)')
parser.add_argument('--guide_policy_path', type=str, default=None, help='path to save the guide policy (default: None)')


args = parser.parse_args()
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
np.random.seed(args.seed)

logger = Logger()
monitor = RL_stats(
    logger=logger,
    allow_plotting=True,
    x_steps=False,
)

env = PointNavigationEnv(
    seed=args.seed,
)
guide_policy_args = json.load(open(f'{args.guide_policy_path}/args.json', 'r'))
guide_policy = Policy(
    obs_dim=env.observation_space.shape[0],
    act_dim=env.action_space.shape[0],
    kl_targ=0.001,
    epochs=20,
    use_rnn=guide_policy_args['use_rnn'],
    servo_kl=True,
    device=device,
    test_mode=True,
)
guide_policy_data = torch.load(f'{args.guide_policy_path}/policy.pkl')
guide_policy.policy_net.load_state_dict(guide_policy_data['policy_net'])
guide_policy_input_normalizer = pickle.load(open(f'{args.guide_policy_path}/scaler.pkl', 'rb'))


input_normalizer = Scaler(env.observation_space.shape[0])

policy = Policy(
    obs_dim=env.observation_space.shape[0],
    act_dim=env.action_space.shape[0],
    kl_targ=0.001,
    epochs=20,
    use_rnn=args.use_rnn,
    servo_kl=True,
    device=device,
)

value_function = ValueFunction(
    obs_dim=env.observation_space.shape[0],
    clip_range=0.5,
    use_rnn=args.use_rnn,
    device=device
)
print("Recurrent value function:", value_function.is_recurrent)

agent = AgentJSRL(
    guide_policy=guide_policy,
    guide_policy_input_normalizer=guide_policy_input_normalizer,
    max_horizon_steps=args.max_horizon_steps,
    horizon_factor_annealing_steps=args.horizon_factor_annealing_steps,
    horizon_update_reward_threshold=args.horizon_update_reward_threshold,
    policy=policy,
    val_func=value_function,
    env=env,
    input_normalizer=input_normalizer,
    logger=logger,
    policy_episodes=args.episodes_per_epoch,
    policy_steps=args.episodes_per_epoch*500,
    gamma1=args.gamma1,
    gamma2=args.gamma2,
    lam=0.98,
    checkpoint_interval=args.checkpoint_interval,
    monitor=monitor,
)

# train agent
rnn = '_rnn' if args.use_rnn else ''

now = datetime.datetime.now().strftime("%y%m%d-%H%M%S")
username = getpass.getuser()
exp_name = args.exp_name + rnn
ep_epoch = f'_{args.episodes_per_epoch}_{args.num_epochs}'

save_path = os.path.join("/home", username, "PointNav", "LiDar-jsrl", exp_name, str(args.seed), now)
if not os.path.exists(save_path):
    os.makedirs(save_path, exist_ok=True)

# save configuration
with open(os.path.join(save_path, 'args.json'), 'w') as f:
    json.dump(vars(args), f, indent=4)

with open(os.path.join(save_path, 'env_configs.json'), 'w') as f:
    json.dump(env.config, f, indent=4)

checkpoint_save_path = os.path.join(save_path, 'checkpoints')
if not os.path.exists(checkpoint_save_path):
    os.makedirs(checkpoint_save_path, exist_ok=True)

# if args.resume_path is not None:
#     agent.load(args.resume_path)

agent.train(train_episodes=args.num_epochs * args.episodes_per_epoch, checkpoint_save_path=checkpoint_save_path)
agent.save(save_path)
agent.monitor.save_figures(save_path)
