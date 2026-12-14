from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.knowledge_base import KnowledgeBase


@dataclass
class EVAConfig:
    """
    Baseline EVA config (continuous reward in [0,1]).
    """

    # Penalize likely pseudo differences (unknown types / low confidence)
    unknown_penalty_weight: float = 0.20
    low_conf_penalty_weight: float = 0.10
    low_conf_threshold: float = 0.55

    # Decision threshold for is_valid
    valid_threshold: float = 0.45


class EvaluatorAgent:
    """
    EVA (Evidence Validator Agent).

    Baseline version:
    - calls KnowledgeBase.evaluate_reasonableness(damage_list, grade)
    - adds penalties for pseudo-diff patterns
    - outputs reward score in [0,1] and debug fields
    """

    def __init__(self, knowledge_base: KnowledgeBase, config: Optional[EVAConfig] = None) -> None:
        self.kb = knowledge_base
        self.config = config or EVAConfig()

    def evaluate(self, damage_list: List[Dict[str, Any]], grade: int) -> Dict[str, Any]:
        kb_eval = self.kb.evaluate_reasonableness(damage_list, grade)
        base_score = float(kb_eval.get("score", 0.0))

        # pseudo-diff penalties
        n = max(1, len(damage_list))
        unknown_cnt = 0
        low_conf_cnt = 0
        for d in damage_list:
            dt = str(d.get("damage_type") or d.get("damage_type_raw") or "")
            if self.kb.normalize_damage_type(dt) == "unknown":
                unknown_cnt += 1
            conf = float(d.get("confidence", 1.0))
            if conf < self.config.low_conf_threshold:
                low_conf_cnt += 1

        penalty_unknown = self.config.unknown_penalty_weight * (unknown_cnt / n)
        penalty_lowconf = self.config.low_conf_penalty_weight * (low_conf_cnt / n)
        penalty = float(np.clip(penalty_unknown + penalty_lowconf, 0.0, 1.0))

        score = float(np.clip(base_score - penalty, 0.0, 1.0))

        # Split signals for later MA-PPO shaping
        consistency_with_rules = float(kb_eval.get("debug", {}).get("suggestion", {}).get("confidence", 0.0))
        supporting = kb_eval.get("debug", {}).get("suggestion", {}).get("supporting_cases", [])
        if isinstance(supporting, list) and len(supporting) > 0:
            # proxy: average similarity score of top cases
            case_scores = [float(c.get("score", 0.0)) for c in supporting if isinstance(c, dict)]
            consistency_with_cases = float(np.clip(np.mean(case_scores), 0.0, 1.0)) if case_scores else 0.0
        else:
            consistency_with_cases = 0.0

        is_valid = bool(score >= self.config.valid_threshold)

        return {
            "score": score,
            "consistency_with_rules": float(np.clip(consistency_with_rules, 0.0, 1.0)),
            "consistency_with_cases": float(np.clip(consistency_with_cases, 0.0, 1.0)),
            "penalty_for_pseudo_diff": penalty,
            "is_valid": is_valid,
            "debug_info": {
                "kb_eval": kb_eval,
                "unknown_cnt": unknown_cnt,
                "low_conf_cnt": low_conf_cnt,
            },
        }
