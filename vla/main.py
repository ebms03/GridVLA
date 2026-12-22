from vla.config import EnvConfig, RewardConfig
from vla.model import VLA
from vla.sim.env import Env, VecEnv
from PIL import Image


# env = Env(EnvConfig(8, 16), RewardConfig(0.99, 0.1, 0.5), 0, True)
# Image.fromarray(env.render().transpose(1, 2, 0)).save(f"out.png")
print(VLA().parameter_breakdown())
