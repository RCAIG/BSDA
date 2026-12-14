from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np


AreaLevel = Literal["small", "medium", "large"]


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _safe_lower(s: str) -> str:
    return (s or "").strip().lower()


@dataclass(frozen=True)
class RetrievedCase:
    id: str
    score: float
    scene_description: str
    structured: Dict[str, Any]


class KnowledgeBase:
    """
    Minimal knowledge base:
    - rules.json: computable grading rules
    - dictionary.json: normalize natural language damage to standard damage_type
    - cases.jsonl: typical historical cases

    NOTE:
    - This is a stub RAG: we use simple vectors (bag-of-types + area/grade one-hot) and cosine similarity.
    - TODO: replace embeddings + retrieval with a real vector DB and LLM/RAG.
    """

    def __init__(
        self,
        rules_path: str | os.PathLike,
        dict_path: str | os.PathLike,
        cases_path: str | os.PathLike,
        *,
        seed: int = 123,
    ) -> None:
        self.rules_path = Path(rules_path)
        self.dict_path = Path(dict_path)
        self.cases_path = Path(cases_path)
        self.rng = np.random.default_rng(seed)

        self.rules = self._load_or_default_rules(self.rules_path)
        self.dictionary = self._load_or_default_dictionary(self.dict_path, self.rules)
        self.cases = self._load_or_default_cases(self.cases_path, self.rules)

        self.damage_types: List[str] = [d["id"] for d in self.rules.get("damage_types", [])]
        self.damage_type_to_meta: Dict[str, Dict[str, Any]] = {
            d["id"]: d for d in self.rules.get("damage_types", [])
        }
        self.area_levels: List[str] = list(self.rules.get("area_levels", ["small", "medium", "large"]))
        self.grades: List[int] = [0, 1, 2]

        self._area_rank: Dict[str, int] = {k: i for i, k in enumerate(self.area_levels)}

        # Build normalization table: synonym -> damage_type
        self._syn_to_type: Dict[str, str] = {}
        for damage_type, syns in self.dictionary.items():
            for s in syns:
                s2 = _safe_lower(s)
                if s2:
                    self._syn_to_type[s2] = damage_type

        # Precompute case embeddings for retrieval
        self._case_vectors: np.ndarray
        self._case_items: List[Dict[str, Any]]
        self._build_case_index()

    # -----------------------------
    # Public APIs
    # -----------------------------

    def normalize_damage_type(self, raw_text: str) -> str:
        """
        Map a natural language description to a standard damage_type via dictionary.json.
        If no match is found, return 'unknown'.

        Strategy (simple, deterministic):
        - exact synonym match (lowercased)
        - substring match: if any synonym appears in raw_text
        """
        t = _safe_lower(raw_text)
        if not t:
            return "unknown"

        if t in self._syn_to_type:
            return self._syn_to_type[t]

        # substring match
        for syn, dtype in self._syn_to_type.items():
            if syn and syn in t:
                return dtype

        return "unknown"

    def get_grading_suggestion(self, damage_list: List[Dict[str, Any]], *, top_k: int = 3) -> Dict[str, Any]:
        """
        Input: effective, structured damages (can be partial)
        Output:
          - suggested_grade: int
          - confidence: float in [0,1]
          - supporting_cases: list of retrieved cases
        """
        # Rule-based suggestion
        rule_grade, rule_conf, matched_rule = self._suggest_grade_by_rules(damage_list)

        # Retrieve similar cases
        query_vec = self._embed_query(damage_list=damage_list, grade=rule_grade)
        supporting_cases = self.retrieve_similar_cases_by_vector(query_vec, top_k=top_k)

        # Slightly boost confidence if retrieval agrees on grade
        agree = 0.0
        if supporting_cases:
            top_grades = [c.structured.get("grade") for c in supporting_cases if isinstance(c.structured, dict)]
            if top_grades:
                agree = float(sum(int(g == rule_grade) for g in top_grades)) / float(len(top_grades))

        confidence = float(np.clip(0.7 * rule_conf + 0.3 * agree, 0.0, 1.0))

        return {
            "suggested_grade": int(rule_grade),
            "confidence": confidence,
            "matched_rule": matched_rule,
            "supporting_cases": [c.__dict__ for c in supporting_cases],
        }

    def evaluate_reasonableness(self, damage_list: List[Dict[str, Any]], grade: int, *, top_k: int = 3) -> Dict[str, Any]:
        """
        For EVA: return a continuous score in [0,1] and textual reasons.
        This is intentionally simple for the first iteration.
        """
        suggestion = self.get_grading_suggestion(damage_list, top_k=top_k)
        sug_grade = int(suggestion["suggested_grade"])
        rule_conf = float(suggestion["confidence"])

        grade_gap = abs(int(grade) - sug_grade)
        grade_score = {0: 1.0, 1: 0.55, 2: 0.15}.get(grade_gap, 0.0)

        # Retrieval consistency: if top cases share the predicted grade
        supporting = suggestion.get("supporting_cases", [])
        case_consistency = 0.5
        if supporting:
            case_grades = [c.get("structured", {}).get("grade") for c in supporting]
            case_grades = [g for g in case_grades if g in self.grades]
            if case_grades:
                case_consistency = float(sum(int(g == grade) for g in case_grades)) / float(len(case_grades))

        # Penalize too many unknowns
        unknown_cnt = sum(1 for d in damage_list if self.normalize_damage_type(str(d.get("damage_type", d.get("damage_type_raw", "")))) == "unknown")
        unk_penalty = float(np.clip(unknown_cnt / max(1, len(damage_list)), 0.0, 1.0))

        score = float(np.clip(0.45 * grade_score + 0.35 * rule_conf + 0.20 * case_consistency - 0.15 * unk_penalty, 0.0, 1.0))

        reasons = []
        reasons.append(f"Rule-suggested grade={sug_grade}, predicted grade={grade}, gap={grade_gap}.")
        reasons.append(f"Rule/case confidence={rule_conf:.3f}, case consistency={case_consistency:.3f}.")
        if unknown_cnt > 0:
            reasons.append(f"Detected {unknown_cnt}/{len(damage_list)} unknown damage types; penalty={unk_penalty:.3f}.")

        return {"score": score, "reasons": reasons, "debug": {"suggestion": suggestion}}

    def retrieve_similar_cases(self, damage_list: List[Dict[str, Any]], grade: Optional[int] = None, *, top_k: int = 3) -> List[RetrievedCase]:
        query_vec = self._embed_query(damage_list=damage_list, grade=grade)
        return self.retrieve_similar_cases_by_vector(query_vec, top_k=top_k)

    def retrieve_similar_cases_by_vector(self, query_vec: np.ndarray, *, top_k: int = 3) -> List[RetrievedCase]:
        if self._case_vectors.size == 0:
            return []
        q = query_vec.astype(np.float32)
        qn = float(np.linalg.norm(q) + 1e-8)
        cv = self._case_vectors
        sims = (cv @ q) / (self._case_norms * qn)
        idxs = np.argsort(-sims)[: top_k]
        out: List[RetrievedCase] = []
        for i in idxs:
            item = self._case_items[int(i)]
            out.append(
                RetrievedCase(
                    id=str(item.get("id", f"case_{int(i):04d}")),
                    score=float(sims[int(i)]),
                    scene_description=str(item.get("scene_description", "")),
                    structured=dict(item.get("structured", {})),
                )
            )
        return out

    # -----------------------------
    # Internal: load defaults
    # -----------------------------

    def _load_or_default_rules(self, path: Path) -> Dict[str, Any]:
        if path.exists():
            return _read_json(path)
        # Default minimal rules (for mock runs)
        return {
            "damage_types": [
                {"id": "wall_damage", "description": "wall damage, cracking, or spalling", "category": "building"},
                {"id": "roof_damage", "description": "roof damage or uplift", "category": "building"},
                {"id": "flooding", "description": "standing water or flooding", "category": "environment"},
                {"id": "lamp_post_tilt", "description": "streetlight or pole tilt", "category": "infrastructure"},
            ],
            "area_levels": ["small", "medium", "large"],
            "grading_rules": [
                {
                    "name": "severe_building_damage",
                    "condition": {"min_building_damages": 3, "min_area_level": "large"},
                    "suggested_grade": 2,
                },
                {
                    "name": "moderate_building_damage",
                    "condition": {"min_building_damages": 2, "min_area_level": "medium"},
                    "suggested_grade": 1,
                },
                {
                    "name": "minor_any_damage",
                    "condition": {"min_total_damages": 1, "min_area_level": "small"},
                    "suggested_grade": 0,
                },
            ],
        }

    def _load_or_default_dictionary(self, path: Path, rules: Dict[str, Any]) -> Dict[str, List[str]]:
        if path.exists():
            return _read_json(path)
        # Default dictionary aligned to default rules
        return {
            "wall_damage": ["wall damage", "wall cracks", "wall spalling", "exterior wall cracks"],
            "roof_damage": ["roof damage", "roof uplift", "missing roof section", "missing roof tiles"],
            "flooding": ["standing water", "flooding", "inundated", "roadway standing water"],
            "lamp_post_tilt": ["tilted streetlight", "tilted pole", "displaced pole"],
        }

    def _load_or_default_cases(self, path: Path, rules: Dict[str, Any]) -> List[Dict[str, Any]]:
        if path.exists():
            return _read_jsonl(path)

        # Default tiny case bank (for mock runs)
        return [
            {
                "id": "case_0001",
                "scene_description": "Moderate wall cracks on the first building.",
                "structured": {
                    "position": "building_1",
                    "damage_type": "wall_damage",
                    "area_level": "medium",
                    "grade": 1,
                },
            },
            {
                "id": "case_0002",
                "scene_description": "Extensive roof damage in multiple areas.",
                "structured": {
                    "position": "building_2",
                    "damage_type": "roof_damage",
                    "area_level": "large",
                    "grade": 2,
                },
            },
            {
                "id": "case_0003",
                "scene_description": "Minor standing water in a small area.",
                "structured": {
                    "position": "road_center",
                    "damage_type": "flooding",
                    "area_level": "small",
                    "grade": 0,
                },
            },
        ]

    # -----------------------------
    # Internal: rules
    # -----------------------------

    def _suggest_grade_by_rules(self, damage_list: List[Dict[str, Any]]) -> Tuple[int, float, Optional[str]]:
        """
        Returns (suggested_grade, confidence, matched_rule_name)
        Confidence is a heuristic based on condition satisfaction.
        """
        grading_rules = self.rules.get("grading_rules", [])
        if not grading_rules:
            return 0, 0.0, None

        # Precompute aggregates
        normalized_types = []
        area_rank_max = -1
        building_cnt = 0
        for d in damage_list:
            dtype = str(d.get("damage_type") or d.get("damage_type_raw") or "")
            dtype = self.normalize_damage_type(dtype) if dtype not in self.damage_type_to_meta else dtype
            normalized_types.append(dtype)

            a = str(d.get("area_level") or "")
            if a in self._area_rank:
                area_rank_max = max(area_rank_max, self._area_rank[a])

            meta = self.damage_type_to_meta.get(dtype, {})
            if meta.get("category") == "building":
                building_cnt += 1

        total_cnt = len(damage_list)

        best = (0, 0.0, None)  # grade, conf, rule_name
        for r in grading_rules:
            cond = dict(r.get("condition", {}))
            ok, strength = self._check_rule_condition(
                cond,
                building_cnt=building_cnt,
                total_cnt=total_cnt,
                max_area_rank=area_rank_max,
            )
            if not ok:
                continue
            grade = int(r.get("suggested_grade", 0))
            conf = float(np.clip(0.5 + 0.5 * strength, 0.0, 1.0))
            # Prefer higher grade; if tie, prefer higher confidence
            if grade > best[0] or (grade == best[0] and conf > best[1]):
                best = (grade, conf, str(r.get("name")))

        # If no rule matches, fall back to grade 0 with low confidence
        if best[2] is None:
            return 0, 0.25, None
        return best

    def _check_rule_condition(
        self,
        cond: Dict[str, Any],
        *,
        building_cnt: int,
        total_cnt: int,
        max_area_rank: int,
    ) -> Tuple[bool, float]:
        """
        Support minimal condition keys:
        - min_building_damages
        - min_total_damages
        - min_area_level (small/medium/large)
        """
        keys = [k for k in ["min_building_damages", "min_total_damages", "min_area_level"] if k in cond]
        if not keys:
            return True, 1.0

        satisfied = 0
        for k in keys:
            if k == "min_building_damages":
                v = int(cond[k])
                if building_cnt >= v:
                    satisfied += 1
            elif k == "min_total_damages":
                v = int(cond[k])
                if total_cnt >= v:
                    satisfied += 1
            elif k == "min_area_level":
                lvl = str(cond[k])
                req = self._area_rank.get(lvl, 0)
                if max_area_rank >= req:
                    satisfied += 1

        ok = satisfied == len(keys)
        strength = float(satisfied) / float(len(keys))
        return ok, strength

    # -----------------------------
    # Internal: embeddings (stub RAG)
    # -----------------------------

    def _build_case_index(self) -> None:
        self._case_items = list(self.cases)
        if not self._case_items:
            self._case_vectors = np.zeros((0, 1), dtype=np.float32)
            self._case_norms = np.zeros((0,), dtype=np.float32)
            return

        vecs = []
        for c in self._case_items:
            structured = dict(c.get("structured", {}))
            vecs.append(self._embed_structured(structured))
        self._case_vectors = np.stack(vecs, axis=0).astype(np.float32)
        self._case_norms = np.linalg.norm(self._case_vectors, axis=1).astype(np.float32) + 1e-8

    @property
    def embedding_dim(self) -> int:
        # damage_types + area_levels + grades
        return len(self.damage_types) + len(self.area_levels) + len(self.grades)

    def _embed_structured(self, structured: Dict[str, Any]) -> np.ndarray:
        """
        Vector = [damage_type one-hot] + [area_level one-hot] + [grade one-hot]
        """
        dt = str(structured.get("damage_type", "unknown"))
        al = str(structured.get("area_level", "small"))
        g = structured.get("grade", None)
        if not isinstance(g, int):
            g = None

        v = np.zeros((self.embedding_dim,), dtype=np.float32)

        if dt in self.damage_types:
            v[self.damage_types.index(dt)] = 1.0

        off = len(self.damage_types)
        if al in self.area_levels:
            v[off + self.area_levels.index(al)] = 1.0

        off2 = off + len(self.area_levels)
        if g in self.grades:
            v[off2 + self.grades.index(int(g))] = 1.0

        return v

    def _embed_query(self, *, damage_list: List[Dict[str, Any]], grade: Optional[int]) -> np.ndarray:
        """
        Query vector: sum of per-damage type one-hot + max area + optional grade.
        """
        v = np.zeros((self.embedding_dim,), dtype=np.float32)

        # damage types: bag-of-types
        for d in damage_list:
            raw = str(d.get("damage_type") or d.get("damage_type_raw") or "")
            dt = raw if raw in self.damage_types else self.normalize_damage_type(raw)
            if dt in self.damage_types:
                v[self.damage_types.index(dt)] += 1.0

        # area: take max area level among damages (if present)
        max_rank = -1
        max_lvl = None
        for d in damage_list:
            al = str(d.get("area_level") or "")
            if al in self._area_rank and self._area_rank[al] > max_rank:
                max_rank = self._area_rank[al]
                max_lvl = al
        off = len(self.damage_types)
        if max_lvl in self.area_levels:
            v[off + self.area_levels.index(max_lvl)] = 1.0

        # grade
        off2 = off + len(self.area_levels)
        if grade in self.grades:
            v[off2 + self.grades.index(int(grade))] = 1.0

        return v
