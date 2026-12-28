import numpy as np


WORLD_SIZE = 8
SPRITE_SIZE = 8

MOVES = np.asarray([np.asarray((0, -1), np.long), np.asarray((-1, 0),
                   np.long), np.asarray((0, 1), np.long), np.asarray((1, 0), np.long)])

COMMAND_TOKENS = 2


def _generate_perimeter():
    row, col = 0, 0
    while row < WORLD_SIZE - 1:
        yield row, col
        row += 1
    while col < WORLD_SIZE - 1:
        yield row, col
        col += 1
    while row > 0:
        yield row, col
        row -= 1
    while col > 0:
        yield row, col
        col -= 1


WORLD_PERIMETER = np.asarray(list(_generate_perimeter()))
