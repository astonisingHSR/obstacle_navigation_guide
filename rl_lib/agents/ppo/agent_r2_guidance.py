import numpy as np
from rl_lib.agents.ppo.agent_mdr2 import Agent

"""

    Adapted from code written by Patrick Coady (pat-coady.github.io)

"""


class AgentGuidance(Agent):
    def __init__(self, policy, val_func, env, input_normalizer, logger, policy_episodes=20, policy_steps=10, gamma1=0.0,
                 gamma2=9.995, lam=0.98, checkpoint_interval=-1, init_prob=0.1,
                 normalize_advantages=True, use_tdlam=False, use_timestep=False, monitor=None, animate=False):
        super().__init__(
            policy,
            val_func,
            env,
            input_normalizer,
            logger,
            policy_episodes,
            policy_steps,
            gamma1,
            gamma2,
            lam,
            checkpoint_interval,
            normalize_advantages,
            use_tdlam,
            use_timestep,
            monitor,
            animate
        )
        self.init_prob = init_prob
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
        # calculate the probability of optimal action
        prob_optimal = np.clip(self.init_prob * (1 - self.current_epoch / (self.total_epochs / 2)), 0.0, 1.0)
        if np.random.uniform() < prob_optimal:
            optima_act = True
        else:
            optima_act = False

        obs, _ = self.env.reset()
        observes, actions, rewards1, rewards2, unscaled_obs = [], [], [], [], []
        done = False
        step = 0.0
        while not done:
            if self.animate:
                self.env.render()
            obs = obs.astype(np.float64).reshape((1, -1))
            unscaled_obs.append(obs.copy())
            if self.input_normalizer is not None:
                obs = self.input_normalizer.apply(obs)
            if self.use_timestep:
                obs = np.append(obs, [[step]], axis=1)  # add time step feature
            observes.append(obs)
            if optima_act:
                env_action = self.env.Optimal_acce()
                action = env_action.reshape((1, -1)).astype(np.float64)
            else:
                action, env_action = self.policy.sample(obs)  # .reshape((1, -1)).astype(np.float64) #[:,0:-1])
            actions.append(action)
            obs, reward, done, reward_info = self.env.step(env_action)
            reward1 = reward[0]
            reward2 = reward[1]
            if not isinstance(reward1, float):
                reward1 = reward1.asscalar()
            if not isinstance(reward1, float):
                reward2 = reward2.asscalar()
            rewards1.append(reward1)
            rewards2.append(reward2)
            step += 1e-3  # increment time step feature
        # logger.log({'Score': sum_rewards})
        return (np.concatenate(observes), np.concatenate(actions), np.array(rewards1, dtype=np.float64),
                np.array(rewards2, dtype=np.float64), np.concatenate(unscaled_obs))
