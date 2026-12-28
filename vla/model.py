import torch
import torch.nn as nn
import torch.nn.functional as F

from vla.constants import COMMAND_TOKENS, MOVES, SPRITE_SIZE, WORLD_SIZE
from vla.sim.rendering import AGENT_SPRITE, OBJECT_COLOR_LOOKUP, OBJECT_SPRITE_LOOKUP
from vla.tokenizer import Tokenizer

EMBED_DIM = 12
VISION_HIDDEN = 12
ACTION_EMBEDDING = 1
ACTION_HIDDEN = 16


class VLA(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.vision = nn.Conv2d(3, VISION_HIDDEN, kernel_size=SPRITE_SIZE,
                                stride=SPRITE_SIZE)

        self.language = nn.Embedding(Tokenizer.vocabulary_size(), EMBED_DIM*2)
        nn.init.normal_(self.language.weight, std=0.02)

        self.action_embed = nn.Conv2d(
            EMBED_DIM, ACTION_EMBEDDING, kernel_size=1
        )

        self.action = nn.Sequential(
            nn.Flatten(),
            nn.Linear(WORLD_SIZE * WORLD_SIZE *
                      ACTION_EMBEDDING, ACTION_HIDDEN),
            nn.LayerNorm(ACTION_HIDDEN),
            nn.SiLU(),
            nn.Linear(ACTION_HIDDEN, ACTION_HIDDEN),
            nn.LayerNorm(ACTION_HIDDEN),
            nn.SiLU(),
            nn.Linear(ACTION_HIDDEN, len(MOVES)),
        )

    def encode_language(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.shape[-1] == COMMAND_TOKENS, f"must provide exactly {COMMAND_TOKENS} tokens, got {tokens.shape[-1]}"
        gamma, beta = self.language(tokens).sum(axis=-2).chunk(2, axis=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma, beta

    @staticmethod
    def modulate_embeddings(vision_embeddings, l_gamma, l_beta):
        return vision_embeddings * (1+l_gamma)+l_beta

    def forward(self, image: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, return_vision_embedding=False, return_action_embeddings=False):
        v = self.vision(image)
        vl = v*(1+gamma)+beta
        ae = self.action_embed(vl)
        q = self.action(ae)
        match (return_vision_embedding, return_action_embeddings):
            case (True, True):
                return q, v, ae
            case (True, False):
                return q, v
            case (False, True):
                return q, ae
            case (False, False):
                return q

    def parameter_breakdown(self) -> str:
        def param_count(m): return sum(p.numel() for p in m.parameters())
        counts = [
            ("total", param_count(self)),
            ("vision", param_count(self.vision)),
            ("language", param_count(self.language)),
            ("action", param_count(self.action))
        ]
        max_count = max(counts, key=lambda name_count: name_count[1])
        pad = len(str(max_count))

        output_string = ""

        for name, count in counts:
            output_string += f"{name:<10} {count:>{pad}}\n"

        module_types = {name: module.__class__.__name__ for name,
                        module in self.named_modules()}

        for name, param in self.named_parameters():
            module_name = name.rsplit(".", 1)[0]
            layer_type = module_types.get(module_name, "Unknown")

            output_string += f"{name:<35} | {layer_type:<15} | {param.numel():>8,} (trainable={param.requires_grad})\n"
        return output_string
