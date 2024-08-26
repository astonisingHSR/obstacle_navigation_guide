import numpy as np
import json
import pickle
import torch
import matplotlib.pyplot as plt

from envs.point_navigation import PointNavigationEnv
from rl_lib.utils.utils import Logger, DictScaler
from rl_lib.agents.ppo.policy_dict import PolicyDict

result_dir = '/home/hsr/PointNav/Obstacles/2c5b5o20m_rnn/1111/240826-203615'
checkpoint_dir = '/checkpoints/epoch_299'

env_config = json.load(open(result_dir + '/env_configs.json', 'r'))
# env_config['hgv'] = False
args = json.load(open(result_dir + '/args.json', 'r'))
logger = Logger()
env = PointNavigationEnv(
    env_config=env_config,
    seed=args["seed"],
    render_mode="human"
)

policy = PolicyDict(
    observation_space=env.observation_space,
    act_dim=env.action_space.shape[0],
    kl_targ=0.001,
    epochs=20,
    use_rnn=args["use_rnn"],
    servo_kl=True,
)
input_normalizer = DictScaler(env.observation_space)
for key in env.observation_space.spaces.keys():
    input_normalizer.stats[key] = pickle.load(open(f'{result_dir + checkpoint_dir}/{key}_scaler.pkl', 'rb'))

policy_data = torch.load(f'{result_dir + checkpoint_dir}/policy.pkl')
policy.policy_net.load_state_dict(policy_data['policy_net'])
policy.test_mode = True

for i in range(10):
    obs, _ = env.reset()
    done = False
    hidden = policy.init_hidden()
    while not done:
        obs = input_normalizer.apply(obs)
        mask = env.get_mask()
        _, env_action, hidden = policy.sample(obs=obs, hxs=hidden, masks=mask)

        obs, _, done, info = env.step(env_action)
        env.render()

        if done:
            break
