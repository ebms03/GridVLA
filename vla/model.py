import torch
import torch.nn as nn

from vla.constants import COMMAND_TOKENS, MOVES, SPRITE_SIZE, WORLD_SIZE
from vla.tokenizer import Tokenizer

EMBED_DIM = 16
VISION_HIDDEN = 16
LANGUAGE_HIDDEN = 16
ACTION_CHANNEL_DOWNSAMPLE = 2
ACTION_HIDDEN = 16


class VLA(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.vision = nn.Sequential(
            nn.Conv2d(3, VISION_HIDDEN, kernel_size=SPRITE_SIZE,
                      stride=SPRITE_SIZE),
            # nn.SiLU(),
            # nn.Conv2d(VISION_HIDDEN, EMBED_DIM, kernel_size=1),
        )

        self.language = nn.Sequential(
            nn.Embedding(Tokenizer.vocabulary_size(),
                         LANGUAGE_HIDDEN//COMMAND_TOKENS),
            nn.Flatten(),
            nn.LayerNorm(LANGUAGE_HIDDEN),
            # nn.Linear(LANGUAGE_HIDDEN, LANGUAGE_HIDDEN),
            # nn.SiLU(),
            nn.Linear(
                LANGUAGE_HIDDEN, EMBED_DIM * 2
            )
        )

        nn.init.normal_(self.language[-1].weight, std=0.02)
        nn.init.normal_(self.language[-1].bias, std=0.02)

        self.action = nn.Sequential(
            nn.Conv2d(EMBED_DIM, ACTION_CHANNEL_DOWNSAMPLE, kernel_size=1),
            nn.LayerNorm([ACTION_CHANNEL_DOWNSAMPLE, WORLD_SIZE, WORLD_SIZE]),
            nn.Flatten(),
            nn.SiLU(),
            nn.Linear(WORLD_SIZE * WORLD_SIZE *
                      ACTION_CHANNEL_DOWNSAMPLE, ACTION_HIDDEN),
            # nn.SiLU(),
            # nn.Linear(ACTION_HIDDEN, ACTION_HIDDEN),
            nn.SiLU(),
            nn.Linear(ACTION_HIDDEN, len(MOVES)),
        )

    def encode_language(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.shape[-1] == COMMAND_TOKENS, f"must provide exactly {COMMAND_TOKENS} tokens, got {tokens.shape[-1]}"
        gamma, beta = self.language(tokens).chunk(2, axis=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma, beta

    def forward(self, image: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, return_vision_embedding=False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        v = self.vision(image)
        q = self.action(v*(1+gamma)+beta)
        if return_vision_embedding:
            return q, v
        else:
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
