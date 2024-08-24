"""

Scaler and Logger adapted from code by Patrick Coady

"""
import numpy as np
import itertools
from gymnasium.spaces import Box, Dict


class Scaler(object):
    """ Generate scale and offset based on running mean and stddev along axis=0

        offset = running mean
        scale = 1 / (stddev + 0.1) / 3 (i.e. 3x stddev = +/- 1.0)
    """

    def __init__(self, shape):
        """
        Args:
            obs_dim: dimension of axis=1
        """
        self.vars = np.zeros(shape)
        self.means = np.zeros(shape)
        self.m = 0
        self.n = 0
        self.first_pass = True

    def update(self, x):
        """ Update running mean and variance (this is an exact method)
        Args:
            x: NumPy array, shape = (N, obs_dim)

        see: https://stats.stackexchange.com/questions/43159/how-to-calculate-pooled-
               variance-of-two-groups-given-known-group-variances-mean
        """
        if self.first_pass:
            self.means = np.mean(x, axis=0)
            self.vars = np.var(x, axis=0)
            self.m = x.shape[0]
            self.first_pass = False
        else:
            n = x.shape[0]
            new_data_var = np.var(x, axis=0)
            new_data_mean = np.mean(x, axis=0)
            new_data_mean_sq = np.square(new_data_mean)
            new_means = ((self.means * self.m) + (new_data_mean * n)) / (self.m + n)
            self.vars = (((self.m * (self.vars + np.square(self.means))) +
                          (n * (new_data_var + new_data_mean_sq))) / (self.m + n) -
                         np.square(new_means))
            self.vars = np.maximum(0.0, self.vars)  # occasionally goes negative, clip
            self.means = new_means
            # print('Scaler: ',self.means,np.sqrt(self.vars))
            self.m += n

    def apply(self, obs):
        """ returns 2-tuple: (scale, offset) """
        scale = 1 / (np.sqrt(self.vars) + 0.1) / 3
        return (obs - self.means) * scale

    def reverse(self, obs):
        scale = 1 / (np.sqrt(self.vars) + 0.1) / 3
        return obs / scale + self.means

    def scale_by_sd(self, obs):
        scale = 1 / (np.sqrt(self.vars) + 0.1) / 3
        return obs * scale


class DictScaler(object):
    """ Generate scale and offset based on running mean and stddev along axis=0

        offset = running mean
        scale = 1 / (stddev + 0.1) / 3 (i.e. 3x stddev = +/- 1.0)
    """

    def __init__(self, observation_space: Dict):
        """
        Args:
            obs_dim: dimension of axis=1
        """
        self.keys = observation_space.spaces.keys()
        self.stats = {key: Scaler(observation_space.spaces[key].shape) for key in self.keys}
        # self.m = 0
        # self.n = 0
        self.first_pass = True

    def update(self, x):
        """ Update running mean and variance (this is an exact method)"""
        for key, value in x.items():
            if isinstance(value, np.ndarray):
                self.stats[key].update(value)
            else:
                raise ValueError(f"Unsupported type for key '{key}': Expected numpy array, got {type(value)}")

    def apply(self, obs):
        """ returns 2-tuple: (scale, offset) """
        return {key: self.stats[key].apply(obs[key]) for key in self.keys}

    def reverse(self, obs):
        return {key: self.stats[key].reverse(obs[key]) for key in self.keys}

    def scale_by_sd(self, obs):
        return {key: self.stats[key].scale_by_sd(obs[key]) for key in self.keys}


class Logger(object):
    """ Simple training logger: saves to file and optionally prints to stdout """

    def __init__(self):
        """
        Args:
        """

        self.write_header = True
        self.log_entry = {}
        self.writer = None  # DictWriter created with first call to write() method
        self.scores = []

    def write(self, display=True):
        """ Write 1 log entry to file, and optionally to stdout
        Log fields preceded by '_' will not be printed to stdout

        Args:
            display: boolean, print to stdout
        """
        if display:
            self.disp(self.log_entry)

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
        self.log_entry.update(items)

    def close(self):
        pass


class Mapminmax(object):
    def __init__(self, x, ymin, ymax):
        self.xmin = np.min(x, axis=0)
        self.xmax = np.max(x, axis=0)
        self.ymin = ymin
        self.ymax = ymax

    def update(self, x):
        self.xmin = np.min(x, axis=0)
        self.xmax = np.max(x, axis=0)

    def apply(self, x):
        y = (self.ymax - self.ymin) * (x - self.xmin) / (self.xmax - self.xmin) + self.ymin
        return y

    def reverse(self, x):
        y = (x - self.ymin) / (self.ymax - self.ymin) * (self.xmax - self.xmin) + self.xmin
        return y


def discretize(x, n, min_action, max_action):
    """
        n is number of samples per dimension
        d is the dimension of x

    """
    x = np.clip(x, min_action, max_action)
    bins = np.linspace(min_action, max_action, n + 1)
    # print(bins)
    indices = np.digitize(x, bins) - 1
    # print(indices)
    idx = indices >= n
    indices[idx] = n - 1
    return indices


class Action_converter(object):
    def __init__(self, action_dim, actions_per_dim, min_action=-1., max_action=1.):
        self.action_dim = action_dim
        self.actions_per_dim = actions_per_dim
        self.min_action = min_action
        self.max_action = max_action
        self.actions = np.linspace(min_action, max_action, actions_per_dim)
        self.action_table = np.asarray(list(itertools.product(self.actions, repeat=action_dim)))
        print(self.action_table)

    def idx2action(self, idx):
        return self.action_table[idx].T

    def action2idx(self, action):
        idx = discretize(action, self.actions_per_dim, self.min_action, self.max_action)
        return idx


def ortho_init(scale=1.0):
    def _ortho_init(shape, dtype, partition_info=None):
        # lasagne ortho init for tf
        shape = tuple(shape)
        if len(shape) == 2:
            flat_shape = shape
        elif len(shape) == 4:  # assumes NHWC
            flat_shape = (np.prod(shape[:-1]), shape[-1])
        else:
            raise NotImplementedError
        a = np.random.normal(0.0, 1.0, flat_shape)
        u, _, v = np.linalg.svd(a, full_matrices=False)
        q = u if u.shape == flat_shape else v  # pick the one with the correct shape
        q = q.reshape(shape)
        return (scale * q[:shape[0], :shape[1]]).astype(np.float32)

    return _ortho_init
