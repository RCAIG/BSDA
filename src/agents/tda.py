from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.knowledge_base import KnowledgeBase


@dataclass
class TDAConfig:
    """
    Baseline (non-RL) TDA config.
    """

    keep_conf_threshold: float = 0.55
    unknown_drop_threshold: float = 0.80  # if unknown and conf < this => drop
    area_levels: Tuple[str, str, str] = ("small", "medium", "large")


def _infer_area_level(raw_description: str, conf: float) -> str:
    """
    Very simple heuristic for area_level.
    Later, this will be replaced by a learned head (PPO).
    """
    t = (raw_description or "").strip()
    # Keyword rules.
    if any(k in t for k in ["large amount", "large area", "severe", "widespread", "piled up", "extensive"]):
        return "large"
    if any(k in t for k in ["obvious", "many", "moderate", "multiple", "clustered"]):
        return "medium"
    # confidence-based fallback
    if conf >= 0.85:
        return "medium"
    if conf <= 0.60:
        return "small"
    return "small"


class TDAScreenerAgent:
    """
    TDA (Temporal Difference/Discrepancy Screener Agent).

    Baseline version:
    - keep/drop by confidence threshold
    - normalize damage type using KnowledgeBase.dictionary
    - infer area_level by simple heuristics

    PPO version (next stage) will:
    - replace these heuristics with TDAPolicy outputs
    - return action_log_probs/entropy tensors for PPO
    """

    def __init__(self, knowledge_base: KnowledgeBase, config: Optional[TDAConfig] = None) -> None:
        self.kb = knowledge_base
        self.config = config or TDAConfig()

    def select_effective_damages(
        self,
        fea_outputs: List[Dict[str, Any]],
        deterministic: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        damages: List[Dict[str, Any]] = []

        for f in fea_outputs:
            conf = float(f.get("confidence", 0.0))
            if conf < self.config.keep_conf_threshold:
                continue

            raw_type = str(f.get("damage_type_raw", "")).strip()
            norm_type = self.kb.normalize_damage_type(raw_type)

            # drop low-conf unknowns
            if norm_type == "unknown" and conf < self.config.unknown_drop_threshold:
                continue

            raw_desc = str(f.get("raw_description", "")).strip()
            area_level = _infer_area_level(raw_desc, conf)
            if area_level not in self.config.area_levels:
                area_level = "small"

            damages.append(
                {
                    "position": str(f.get("position", "global")),
                    "damage_type": norm_type,
                    "damage_type_raw": raw_type,
                    "area_level": area_level,
                    "confidence": conf,
                    "raw_description": raw_desc,
                }
            )

        # Baseline: no PPO logprob/entropy yet
        return damages, None, None
