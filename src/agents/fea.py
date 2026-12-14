from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.knowledge_base import KnowledgeBase
from src.vlm.local_vlm_client import LOCAL_MODELVLClient, LOCAL_MODELVLConfig, try_parse_json_loose


def _to_numpy_image(x: Any) -> np.ndarray:
    """
    Accept:
    - np.ndarray (H,W,C) uint8/float
    - torch.Tensor (C,H,W) float in [0,1] or uint8
    Return:
    - np.ndarray (H,W,C) float32 in [0,1]
    """
    if isinstance(x, np.ndarray):
        arr = x
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            pass
        elif arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        else:
            raise ValueError(f"Unsupported ndarray image shape: {arr.shape}")
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        # assume 0..255 if max>1.5
        if float(arr.max()) > 1.5:
            arr = arr / 255.0
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        return np.clip(arr, 0.0, 1.0)

    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3, 4):
            t = t.permute(1, 2, 0)
        elif t.ndim == 2:
            t = t.unsqueeze(-1)
        else:
            raise ValueError(f"Unsupported tensor image shape: {tuple(t.shape)}")
        arr = t.numpy().astype(np.float32)
        if float(arr.max()) > 1.5:
            arr = arr / 255.0
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        return np.clip(arr, 0.0, 1.0)

    raise TypeError(f"Unsupported image type: {type(x)}")


def _to_pil_image(x: Any) -> "object":
    """
    Convert numpy/tensor image to PIL.Image in RGB.
    Kept as a local helper to avoid hard dependency when VLM isn't used.
    """
    from PIL import Image  # type: ignore

    arr = _to_numpy_image(x)  # float32 [0,1]
    arr_u8 = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(arr_u8, mode="RGB")


@dataclass
class FEAConfig:
    """
    Real VLM-backed FEA configuration (LOCAL_MODEL).
    """

    model_path: str = "./models/LOCAL_MODEL"
    device: str = "auto"
    torch_dtype: str = "auto"
    max_new_tokens: int = 700
    temperature: float = 0.0
    hf_token: Optional[str] = None

    # Output constraints
    max_features: int = 10


def _build_fea_prompt(semantic_positions: Sequence[str], *, max_features: int) -> str:
    """
    Ask LOCAL_MODEL to output a compact JSON array of candidate damage features.
    """
    pos_str = ", ".join([str(p) for p in semantic_positions])
    return f"""
You are a bi-temporal post-disaster street-view Feature Extraction Agent (FEA).

You will receive two images from the same location:
- Image A: pre-disaster
- Image B: post-disaster

Task: focus only on visible changes that may be disaster-related. Ignore irrelevant differences such as season, lighting, vehicles, or pedestrians.

Output ONLY valid JSON, with no extra text, markdown, or code fences.

Output format: a JSON array where each item is a candidate damage feature:
[
  {{
    "position": "must be selected from the provided list, or use global",
    "raw_description": "English, one sentence describing the visible change",
    "damage_type_raw": "English phrase, such as flooding, fallen tree, building debris, roof damage, wall cracks, or road damage",
    "confidence": 0.0-1.0
  }},
  ...
]

Constraints:
- position candidates: [{pos_str}]. Use "global" if no specific position applies.
- Output at most {int(max_features)} items. If there are almost no disaster-related changes, output [].
- confidence should reflect how likely the change is disaster-related.

Again: output ONLY a JSON array.
""".strip()


class FeatureExtractorAgent:
    """
    FEA using real LOCAL_MODEL (local model path).
    """

    _shared_client: Optional[LOCAL_MODELVLClient] = None
    _shared_key: Optional[str] = None

    def __init__(
        self,
        semantic_positions: Sequence[str],
        knowledge_base: KnowledgeBase,
        config: Optional[FEAConfig] = None,
    ) -> None:
        self.semantic_positions = list(semantic_positions)
        self.kb = knowledge_base
        self.config = config or FEAConfig()

        key = f"{self.config.model_path}|{self.config.device}|{self.config.torch_dtype}"
        if FeatureExtractorAgent._shared_client is None or FeatureExtractorAgent._shared_key != key:
            qcfg = LOCAL_MODELVLConfig(
                model_path=self.config.model_path,
                device=self.config.device,
                torch_dtype=self.config.torch_dtype,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                hf_token=self.config.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN"),
            )
            FeatureExtractorAgent._shared_client = LOCAL_MODELVLClient(qcfg)
            FeatureExtractorAgent._shared_key = key

        self.client = FeatureExtractorAgent._shared_client
        assert self.client is not None

    def extract_features(self, pre_img: Any, post_img: Any) -> List[Dict[str, Any]]:
        prompt = _build_fea_prompt(self.semantic_positions, max_features=self.config.max_features)

        pre_pil = _to_pil_image(pre_img)
        post_pil = _to_pil_image(post_img)

        raw = self.client.infer(prompt=prompt, images=[pre_pil, post_pil])
        parsed = try_parse_json_loose(raw)

        feats: Optional[List[Dict[str, Any]]] = None
        if isinstance(parsed, list):
            feats = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("features"), list):
            feats = parsed["features"]

        if feats is None:
            raise ValueError(f"LOCAL_MODEL output JSON parsing failed. Raw head: {raw[:500]}")

        outputs: List[Dict[str, Any]] = []
        for item in feats[: self.config.max_features]:
            if not isinstance(item, dict):
                continue
            pos = str(item.get("position", "global"))
            if pos != "global" and pos not in self.semantic_positions:
                pos = "global"
            conf = item.get("confidence", 0.5)
            try:
                conf_f = float(conf)
            except Exception:
                conf_f = 0.5
            conf_f = float(np.clip(conf_f, 0.0, 1.0))

            outputs.append(
                {
                    "position": pos,
                    "raw_description": str(item.get("raw_description", "")).strip(),
                    "damage_type_raw": str(item.get("damage_type_raw", "")).strip(),
                    "confidence": conf_f,
                    "debug": {"vlm": "LOCAL_MODEL"},
                }
            )

        return outputs
