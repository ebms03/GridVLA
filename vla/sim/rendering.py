
import numpy as np

from vla.constants import SPRITE_SIZE
from vla.sim.objects import COLORED_OBJECTS, OBJECT_COLORS, OBJECT_TYPES


def _sprite(art: str) -> np.ndarray:
    mask = np.asarray([[px == "#" for px in row] for row in art.split()], np.uint8)
    assert mask.shape == (SPRITE_SIZE, SPRITE_SIZE)
    return mask


def _color(r: int, g: int, b: int) -> np.ndarray:
    return np.asarray((r, g, b), np.uint8)[:, None, None]


AGENT_SPRITE = _color(255, 255, 255) * _sprite("""
...##...
.##..##.
.#.##.#.
#.####.#
#.####.#
.#.##.#.
.##..##.
...##...
""")

OBJECT_COLOR_LOOKUP = {
    "red": _color(255, 0, 0),
    "green": _color(0, 255, 0),
    "blue": _color(0, 0, 255),
    "yellow": _color(255, 255, 0),
    "pink": _color(255, 105, 180),
    "orange": _color(255, 165, 0),
    "purple": _color(128, 0, 128),
    "cyan": _color(0, 255, 255),
}

OBJECT_SPRITE_LOOKUP = {
    "square": _sprite("""
........
.######.
.######.
.######.
.######.
.######.
.######.
........
"""),
    "circle": _sprite("""
..####..
.######.
########
########
########
########
.######.
..####..
"""),
    "X": _sprite("""
##....##
.##..##.
..####..
...##...
...##...
..####..
.##..##.
##....##
"""),
    "verticalbar": _sprite("""
...##...
...##...
...##...
...##...
...##...
...##...
...##...
...##...
"""),
    "horizontalbar": _sprite("""
........
........
........
########
########
........
........
........
"""),
    "diagonalbar": _sprite("""
##......
.##.....
..##....
...##...
....##..
.....##.
......##
.......#
"""),
    "righttriangle": _sprite("""
#.......
##......
###.....
####....
#####...
######..
#######.
########
"""),
    "plus": _sprite("""
...##...
...##...
...##...
########
########
...##...
...##...
...##...
"""),
}

assert all(c in OBJECT_COLOR_LOOKUP for c in OBJECT_COLORS)
assert all(o in OBJECT_SPRITE_LOOKUP for o in OBJECT_TYPES)


def _precompute_colored_sprites():
    sprites = []
    for co in COLORED_OBJECTS:
        c, o = co.split()
        sprites.append(OBJECT_COLOR_LOOKUP[c]*OBJECT_SPRITE_LOOKUP[o])
    return sprites


COLORED_SPRITES = _precompute_colored_sprites()


# row col is world coord, will be multiplied by SPRITE_SIZE
def stamp(destination_image, sprite, row, col):
    row, col = int(row) * SPRITE_SIZE, int(col) * SPRITE_SIZE
    destination_image[:, row:row+SPRITE_SIZE, col:col+SPRITE_SIZE] = sprite
