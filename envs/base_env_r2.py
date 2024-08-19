from typing import Optional, TypeVar, Generic, Tuple, Dict, Any, SupportsFloat, List

import abc
import numpy as np

ObsType = TypeVar("ObsType")
ActType = TypeVar("ActType")


class BaseEnvR2(abc.ABC, Generic[ObsType, ActType]):

    @abc.abstractmethod
    def step(self, action) -> Tuple[ObsType, List[SupportsFloat], bool, Dict[str, Any]]:
        raise NotImplementedError

    def reset(self, seed: Optional[int] = None) -> Tuple[ObsType, Dict]:  # type: ignore
        # Initialize the RNG if the seed is manually passed
        if seed is not None:
            self._seed = seed
            self.np_random = np.random.Generator(np.random.PCG64(seed=seed))

    @abc.abstractmethod
    def render(self):
        raise NotImplementedError

    @property
    def observation_space(self):
        raise NotImplementedError

    @property
    def action_space(self):
        raise NotImplementedError

    def optimal_action(self, obs: ObsType) -> ActType:
        raise NotImplementedError


