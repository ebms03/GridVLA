import torch
import torch.nn as nn
import torch.nn.functional as F

from vla.constants import WORLD_SIZE
from vla.model import EMBED_DIM, ACTION_EMBEDDING
from vla.sim.env import EMPTY_ID, ID_COUNT
from vla.sim.objects import COLORED_OBJECTS

EMPTY_CLASS_WEIGHT = 0.05

AUX_STATS_KEYS = (
    "auxloss",
    "auxloss_v",
    "auxloss_l",
    "auxloss_target",
    "auxloss_agent",
    "sparseloss",
    "sparseloss_v",
    "sparseloss_l",
    "sparseloss_target",
    "sparseloss_agent",
    "auxacc_v",
    "auxacc_l",
    "auxacc_target",
    "auxacc_agent",
)


class AuxiliaryHeads(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.vision = nn.Conv2d(EMBED_DIM, ID_COUNT, kernel_size=1)
        self.language = nn.Linear(EMBED_DIM * 2, len(COLORED_OBJECTS))
        self.target = nn.Conv2d(ACTION_EMBEDDING, 1, kernel_size=1)
        self.agent = nn.Conv2d(ACTION_EMBEDDING, 1, kernel_size=1)
        entity_class_weights = torch.ones(ID_COUNT, dtype=torch.float)
        entity_class_weights[EMPTY_ID] = EMPTY_CLASS_WEIGHT
        self.register_buffer("entity_class_weights", entity_class_weights)
        all_batches = torch.arange(0, batch_size).long()
        self.register_buffer("all_batches", all_batches)

    def forward(
        self,
        vision_embeddings: torch.Tensor,
        action_embeddings: torch.Tensor,
        gammas: torch.Tensor,
        betas: torch.Tensor,
        entitymaps: torch.Tensor,
        agent_positions: torch.Tensor,
        target_positions: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        language_features = torch.cat(
            (gammas.flatten(1), betas.flatten(1)), dim=1
        )
        agent_row = agent_positions[:, 0].long()
        agent_col = agent_positions[:, 1].long()
        agent_idx = agent_row * WORLD_SIZE + agent_col
        agent_logits = self.agent(action_embeddings).flatten(1)

        target_row = target_positions[:, 0].long()
        target_col = target_positions[:, 1].long()
        target_idx = target_row * WORLD_SIZE + target_col
        target_logits = self.target(action_embeddings).flatten(1)

        vision_logits = self.vision(vision_embeddings)
        language_logits = self.language(language_features)

        vision_loss = F.cross_entropy(
            vision_logits, entitymaps, weight=self.entity_class_weights
        )
        language_loss = F.cross_entropy(language_logits, target_ids)
        target_loss = F.cross_entropy(target_logits, target_idx.long())
        agent_loss = F.cross_entropy(agent_logits, agent_idx.long())

        vision_sparse = vision_embeddings.abs().mean()
        language_sparse = language_features.abs().mean()
        target_sparse = target_logits.abs().mean()
        agent_sparse = agent_logits.abs().mean()

        with torch.no_grad():
            vision_pred = vision_logits.argmax(dim=1)
            occupied = entitymaps != EMPTY_ID
            vision_acc = (
                vision_pred[occupied] == entitymaps[occupied]
            ).float().mean()
            language_acc = (
                language_logits.argmax(dim=1) == target_ids
            ).float().mean()
            target_acc = (
                target_logits.argmax(dim=1) == target_idx
            ).float().mean()
            agent_acc = (
                agent_logits.argmax(dim=1) == agent_idx
            ).float().mean()

        return {
            "auxloss": vision_loss + language_loss + target_loss + agent_loss,
            # "auxloss":  target_loss + agent_loss,
            "auxloss_v": vision_loss,
            "auxloss_l": language_loss,
            "auxloss_target": target_loss,
            "auxloss_agent": agent_loss,
            "sparseloss": vision_sparse,
            "sparseloss_v": vision_sparse,
            "sparseloss_l": language_sparse,
            "sparseloss_target": target_sparse,
            "sparseloss_agent": agent_sparse,
            "auxacc_v": vision_acc,
            "auxacc_l": language_acc,
            "auxacc_target": target_acc,
            "auxacc_agent": agent_acc,
        }
