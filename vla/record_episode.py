
from pathlib import Path

import torch
import tyro
from PIL import Image

from vla.config import Config, EnvConfig, RewardConfig
from vla.model import VLA
from vla.seeding import set_global_seed
from vla.sim.env import Env
from vla.sim.objects import COLORED_OBJECTS


def record_episode(model: VLA, env: Env):
    all_obs = [env.render()]
    tokens = torch.from_numpy(env.target_object_command_tokens()).unsqueeze(0)
    while True:
        with torch.inference_mode():
            gamma, beta = model.encode_language(tokens)
            torch_obs = Env.obs_to_device(all_obs[-1], "cpu").unsqueeze(0)
            q_values = model(torch_obs, gamma, beta)
            action = q_values.argmax(-1)
            reward, done, truncated, info = env.step(action, autoreset=False)
            all_obs.append(env.render())
            if done or truncated:
                break

    return all_obs


if __name__ == "__main__":
    args = tyro.cli(Config)
    set_global_seed(args.seed)
    ckpt = torch.load(args.startfrom)
    model = VLA()
    model.eval()
    model.load_state_dict(ckpt["policy_state_dict"])
    env = Env(EnvConfig.from_config(args),
              RewardConfig.from_config(args), args.seed, train=False)

    imgs = record_episode(model, env)
    pad = len(str(len(imgs)))
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    for i, img in enumerate(imgs):
        Image.fromarray(img.transpose(1, 2, 0)).save(
            outdir.joinpath(f"img{i:0{pad}}.png")
        )
    with open(outdir.joinpath("__target.txt"), "w+") as f:
        f.write(COLORED_OBJECTS[env.target_obj_id])
