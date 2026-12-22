import numpy as np


WORLD_SIZE = 8
SPRITE_SIZE = 8

MOVES = np.asarray([np.asarray((0, -1), np.long), np.asarray((-1, 0),
                   np.long), np.asarray((0, 1), np.long), np.asarray((1, 0), np.long)])

COMMAND_TOKENS = 2


def _generate_perimeter():
    x, y = 0, 0
    while x < WORLD_SIZE - 1:
        yield x, y
        x += 1
    while y < WORLD_SIZE - 1:
        yield x, y
        y += 1
    while x > 0:
        yield x, y
        x -= 1
    while y > 0:
        yield x, y
        y -= 1


WORLD_PERIMETER = np.asarray(list(_generate_perimeter()))
