from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch


@dataclass
class LOCAL_MODELVLConfig:
    """
    Runtime config for local LOCAL_MODEL models.
    """

    model_path: str = "./models/LOCAL_MODEL"
    device: str = "auto"  # "cuda" | "cpu" | "auto"
    torch_dtype: str = "auto"  # "auto" | "float16" | "bfloat16" | "float32"
    max_new_tokens: int = 512
    temperature: float = 0.0
    hf_token: Optional[str] = None


def strip_code_fences(text: str) -> str:
    text = text.strip()
    fence_pattern = re.compile(r"^```[a-zA-Z0-9_+-]*\s*(.*:)```$", re.DOTALL)
    m = fence_pattern.match(text)
    if m:
        return m.group(1).strip()
    return text


def extract_json_candidate(text: str) -> str:
    text = strip_code_fences(text)
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1].strip()

    first_a = text.find("[")
    last_a = text.rfind("]")
    if first_a != -1 and last_a != -1 and last_a > first_a:
        return text[first_a : last_a + 1].strip()

    return text.strip()


def try_parse_json_loose(text: str) -> Optional[Any]:
    """
    Extract and parse JSON from model outputs, with a few robustness fixes.
    """
    candidate = extract_json_candidate(text)

    # direct
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    fixed = candidate

    # common: single quotes
    if "'" in fixed and fixed.count('"') < 2:
        fixed = fixed.replace("'", '"')

    # remove line comments
    lines = []
    for line in fixed.splitlines():
        line = re.split(r"//|#", line, maxsplit=1)[0]
        lines.append(line)
    fixed = "\n".join(lines)

    # remove trailing commas
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)

    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        return None


class LOCAL_MODELVLClient:
    """
    Minimal LOCAL_MODEL client wrapper (local path).

    Implementation is aligned with existing repo scripts:
    - `damage_classification.py`
    - `perception_agent.py`
    """

    def __init__(self, config: LOCAL_MODELVLConfig) -> None:
        self.config = config

        # Lazy import to keep non-VLM usage working
        from transformers import AutoProcessor  # type: ignore

        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if config.torch_dtype == "auto":
            if self.device.startswith("cuda"):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        else:
            dtype = getattr(torch, config.torch_dtype)

        try:
            self.processor = AutoProcessor.from_pretrained(
                config.model_path, trust_remote_code=True, token=config.hf_token
            )
        except ValueError as e:
            msg = str(e)
            # Common when transformers is too old for LOCAL_MODEL
            if "model type `local_vlm_model_type`" in msg or "local_vlm_model_type" in msg:
                raise RuntimeError(
                    "Your Transformers version is too old to load LOCAL_MODEL (model_type=local_vlm_model_type).\n"
                    "Please upgrade Transformers (recommended: latest) and retr<LOCAL_PATH>"
                    "  - pip install -U transformers accelerate\n"
                    "  - or pip install git+http<LOCAL_PATH>"
                    "Optional (LOCAL_MODEL multimodal utils):\n"
                    "  - pip install your-vlm-utils[decord]\n"
                    f"Original error: {e}"
                ) from e
            raise

        # Prefer the dedicated class if available in your transformers version
        model = None
        try:
            from transformers import LOCAL_MODEL2_5_VLForConditionalGeneration  # type: ignore

            model = LOCAL_MODEL2_5_VLForConditionalGeneration.from_pretrained(
                config.model_path,
                torch_dtype=dtype,
                device_map="auto" if self.device != "cpu" else None,
                trust_remote_code=True,
                token=config.hf_token,
            )
        except Exception:
            # Fallback to generic auto class (works on newer transformers as well)
            from transformers import AutoModelForVision2Seq  # type: ignore

            model = AutoModelForVision2Seq.from_pretrained(
                config.model_path,
                torch_dtype=dtype,
                device_map="auto" if self.device != "cpu" else None,
                trust_remote_code=True,
                token=config.hf_token,
            )

        self.model = model
        if self.device == "cpu":
            self.model.to(self.device)

    @torch.inference_mode()
    def infer(self, *, prompt: str, images: List["object"]) -> str:
        """
        images: list of PIL.Image (or objects accepted by processor)
        """
        content = [{"type": "text", "text": prompt}]
        for im in images:
            content.append({"type": "image", "image": im})

        messages = [{"role": "user", "content": content}]
        chat_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        model_inputs = self.processor(
            text=chat_prompt,
            images=images,
            return_tensors="pt",
        ).to(self.device)

        output_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            do_sample=self.config.temperature > 0,
        )

        generated = output_ids[:, model_inputs["input_ids"].shape[-1] :]
        text = self.processor.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0]
        return text.strip()
