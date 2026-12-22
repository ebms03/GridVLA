
from itertools import product


OBJECT_TYPES = ["square", "circle", "X", "verticalbar",
                "horizontalbar", "diagonalbar", "righttriangle", "plus"]
OBJECT_COLORS = ["red", "green", "blue",
                 "yellow", "pink", "orange", "purple", "cyan"]

# never appear during training, used to teest generalization
HELD_OUT_OBJECTS = [
    "red square", "green circle", "blue X", "yellow verticalbar", "pink horizontalbar", "orange diagonalbar", "purple righttriangle", "cyan plus"
]

# colored objects have an id given by position in COLORED_OBJECTS array
COLORED_OBJECTS = [f"{c} {o}" for c, o in product(OBJECT_COLORS, OBJECT_TYPES)]
OBJECT_ID_LOOKUP = {o: i for i, o in enumerate(COLORED_OBJECTS)}

TRAINING_OBJECTS = [
    co for co in COLORED_OBJECTS if co not in HELD_OUT_OBJECTS
]

TRAINING_OBJECTS_IDS = [OBJECT_ID_LOOKUP[to] for to in TRAINING_OBJECTS]
HELD_OUT_OBJECTS_IDS = [OBJECT_ID_LOOKUP[ho] for ho in HELD_OUT_OBJECTS]
ALL_OBJECTS_IDS = list(range(len(COLORED_OBJECTS)))
