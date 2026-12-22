from enum import Enum
import random

import numpy as np
import torch


class SeedCategory(Enum):
    Train = 0
    Eval = 1


def get_seeds(base_seed: int, n_seeds: int, cat: SeedCategory):
    ss = np.random.SeedSequence(base_seed, spawn_key=(cat.value,))
    return ss.generate_state(n_seeds, np.uint64)


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
