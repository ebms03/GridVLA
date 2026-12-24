import math
import sys
import torch
import matplotlib.pyplot as plt
from PIL import Image

from vla.config import EnvConfig, RewardConfig
from vla.model import VLA
from vla.sim.env import Env

print(VLA().parameter_breakdown())

# Image.fromarray(
#     Env(EnvConfig(12, 0), RewardConfig(0, 0, 0),
#         1, False).render().transpose(1, 2, 0)
# ).save("out.png")


def nice_grid(n):
    if n <= 0:
        return (0, 0)
    w = math.ceil(math.sqrt(n))
    h = math.ceil(n / w)
    return w, h


state_dict = torch.load(
    sys.argv[-1], map_location="cpu", weights_only=True
)["policy_state_dict"]
# VLA().load_state_dict(state_dict)

weights = state_dict["vision.0.weight"]

w_min, w_max = weights.min(), weights.max()
weights = (weights - w_min) / (w_max - w_min + 1e-8)


fig, axes = plt.subplots(*nice_grid(len(weights)), figsize=(12, 6))
for i, (ax, w) in enumerate(zip(axes.flat, weights)):
    img = w.permute(1, 2, 0).numpy()
    ax.imshow(img)
    ax.axis("off")


plt.tight_layout()
plt.show()
