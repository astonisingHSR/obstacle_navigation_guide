from rl_lib.agents.ppo.policy_pt import Policy


class PolicyRNN(Policy):
    """
    Policy class for PPO algorithm with RNN.
    """

    def __init__(self, obs_dim, act_dim, actions_per_dim=3, kl_targ=0.001, epochs=20, discretize=False,
                 network_scale=10, test_mode=False, shuffle=True,
                 entropy_coeff=0.0, servo_kl=False, beta=0.1):
        super().__init__(obs_dim, act_dim, actions_per_dim, kl_targ, epochs, discretize,
                         network_scale, test_mode, shuffle, entropy_coeff, servo_kl, beta)