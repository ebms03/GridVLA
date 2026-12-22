

from itertools import chain

import numpy as np

from vla.sim.objects import OBJECT_COLORS, OBJECT_TYPES


class Tokenizer:
    _LOOKUP = {
        string: i
        for i, string
        in enumerate(chain(OBJECT_COLORS, OBJECT_TYPES))
    }

    def tokenize(string: str):
        return np.asarray([Tokenizer._LOOKUP[token] for token in string.split()], np.long)

    def vocabulary_size():
        return len(Tokenizer._LOOKUP)
