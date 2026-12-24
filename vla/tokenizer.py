

from itertools import chain

import numpy as np

from vla.sim.objects import OBJECT_COLORS, OBJECT_TYPES


class Tokenizer:
    _LOOKUP = {
        string: i
        for i, string
        in enumerate(chain(OBJECT_COLORS, OBJECT_TYPES))
    }
    _REVERSE_LOOKUP = {
        v: k for k, v in _LOOKUP.items()
    }

    def tokenize(string: str):
        return np.asarray([Tokenizer._LOOKUP[token] for token in string.split()], np.long)

    def untokenize(tokens: np.ndarray):
        return [Tokenizer._REVERSE_LOOKUP[t] for t in tokens]

    def vocabulary_size():
        return len(Tokenizer._LOOKUP)
