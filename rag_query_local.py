#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rag_query_local.py

details FAISS details（<LOCAL_PATH>
- details：faiss_gov_text.index + faiss_gov_text_meta.jsonl（details，IndexFlatIP + normalize）
- details：gov_docs_chunks.jsonl（details chunk_id details）
- details：details LOCAL_MODEL details（details ./models/LOCAL_MODEL）

details：
  python rag_query_local.py --question "detailsRAPID？"

details：
  pip install -U faiss-cpu sentence-transformers transformers torch tqdm
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


LOGGER = logging.getLogger("rag_query_local")

# details build_faiss_gov_multimodal.py details（details embedding details）
DEFAULT_TEXT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# details LLM
DEFAULT_LLM = "./models/LOCAL_MODEL"


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    try:
        return str(x).strip()
    except Exception:
        return ""


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return list(iter_jsonl(path))


def load_chunks_by_id(chunks_jsonl: Path) -> Dict[str, Dict[str, Any]]:
    """
    details gov_docs_chunks.jsonl details chunk_id -> chunk_obj details。
    details，details。
    """
    out: Dict[str, Dict[str, Any]] = {}
    for obj in iter_jsonl(chunks_jsonl):
        cid = safe_str(obj.get("chunk_id", ""))
        if cid:
            out[cid] = obj
    return out


@dataclass(frozen=True)
class ArtifactPaths:
    artifacts_dir: Path

    @property
    def chunks_jsonl(self) -> Path:
        return self.artifacts_dir / "gov_docs_chunks.jsonl"

    @property
    def text_index(self) -> Path:
        return self.artifacts_dir / "faiss_gov_text.index"

    @property
    def text_meta(self) -> Path:
        return self.artifacts_dir / "faiss_gov_text_meta.jsonl"


def search_text_faiss(
    *,
    query: str,
    paths: ArtifactPaths,
    top_k: int = 8,
    embed_model: str = DEFAULT_TEXT_EMBED_MODEL,
    normalize_embeddings: bool = True,
) -> List[Dict[str, Any]]:
    """
    details：details top_k details meta，details score、rank。
    """
    query = safe_str(query)
    if not query:
        return []

    try:
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "details。details：pip install -U faiss-cpu sentence-transformers transformers torch tqdm"
        ) from e

    if not paths.text_index.exists():
        raise FileNotFoundError(f"details：{paths.text_index}")
    if not paths.text_meta.exists():
        raise FileNotFoundError(f"details meta：{paths.text_meta}")

    index = faiss.read_index(str(paths.text_index))
    meta = load_jsonl(paths.text_meta)

    encoder = SentenceTransformer(embed_model)
    q = encoder.encode([query], convert_to_numpy=True, normalize_embeddings=normalize_embeddings).astype("float32")
    scores, ids = index.search(q, int(top_k))

    out: List[Dict[str, Any]] = []
    for rank, (s, idx) in enumerate(zip(scores[0].tolist(), ids[0].tolist()), start=1):
        if idx < 0 or idx >= len(meta):
            continue
        m = dict(meta[int(idx)])
        m["rank"] = int(rank)
        m["score"] = float(s)
        out.append(m)
    return out


def _truncate(text: str, max_chars: int = 1200) -> str:
    t = safe_str(text)
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 20].rstrip() + " ...[details]"


def _is_garbage_text(text: str, *, min_alnum: int = 30) -> bool:
    """
    details PDF details“details/details”details。
    details：details（details）details，details。
    """
    t = safe_str(text)
    if not t:
        return True
    # details：details/details/details
    kept = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", t)
    return len(kept) < int(min_alnum)


def build_rag_prompt(*, question: str, contexts: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    details LOCAL_MODEL chat messages。
    """
    ctx_lines: List[str] = []
    for i, c in enumerate(contexts, start=1):
        raw_path = safe_str(c.get("raw_path", ""))
        page = c.get("page", None)
        title = safe_str(c.get("title", ""))
        section = safe_str(c.get("section", ""))
        chunk_id = safe_str(c.get("chunk_id", ""))
        doc_id = safe_str(c.get("doc_id", ""))
        text = safe_str(c.get("text", ""))
        citation = f"{doc_id} | {chunk_id}"
        if page is not None:
            citation += f" | page={page}"
        if raw_path:
            citation += f" | {raw_path}"

        header = f"[details{i}] {citation}"
        meta = f"title={title} | section={section}".strip()
        body = _truncate(text, 1600)
        ctx_lines.append(header + "\n" + meta + "\n" + body)

    ctx_block = "\n\n".join(ctx_lines) if ctx_lines else "(details)"

    system = (
        "details，details。\n"
        "details：\n"
        "1) details【details】details；details，details“details/details”。\n"
        "2) details，details（details2）。\n"
        "3) details/details、details/details、details，details。"
    )

    user = f"details：{safe_str(question)}\n\ndetails：\n{ctx_block}\n\ndetails："

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def load_local_llm(model_name: str, *, device_map: str = "auto"):
    """
    details LOCAL_MODEL details（details）。
    """
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as e:
        raise RuntimeError("details transformers/torch。details：pip install -U transformers torch") from e

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
        trust_remote_code=True,
    )
    return tokenizer, model


def generate_answer(
    *,
    question: str,
    contexts: List[Dict[str, Any]],
    llm_path: str = DEFAULT_LLM,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.85,
    repetition_penalty: float = 1.1,
) -> str:
    import torch  # type: ignore

    tokenizer, model = load_local_llm(llm_path)
    messages = build_rag_prompt(question=question, contexts=contexts)
    text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            do_sample=(float(temperature) > 1e-6),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
        )

    gen_only = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    text = tokenizer.batch_decode(gen_only, skip_special_tokens=True)[0].strip()

    # details
    text = re.sub(r"^(details|details|Response|Answer)\s*[:：]\s*", "", text, flags=re.IGNORECASE).strip()
    return text


def enrich_with_chunk_text(hits: List[Dict[str, Any]], chunks_by_id: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for h in hits:
        cid = safe_str(h.get("chunk_id", ""))
        chunk = chunks_by_id.get(cid, {})
        merged = dict(h)
        # details（meta details page，details chunk details）
        merged["text"] = safe_str(chunk.get("text", ""))
        if merged.get("page", None) is None and chunk.get("page", None) is not None:
            merged["page"] = chunk.get("page", None)
        if not safe_str(merged.get("raw_path", "")) and safe_str(chunk.get("raw_path", "")):
            merged["raw_path"] = safe_str(chunk.get("raw_path", ""))
        return_out = merged
        out.append(return_out)
    return out


def _expand_query_for_retrieval(q: str) -> str:
    """
    details query details：details/details，details，details。
    """
    qq = safe_str(q)
    if not qq:
        return qq
    if "RAPID" in qq.upper():
        return qq + " RAPID operating framework"
    return qq


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="details FAISS + details LOCAL_MODEL：RAG details（gov docs）")
    p.add_argument(
        "--artifacts_dir",
        type=str,
        default="",
        help="RAG artifacts details（details faiss_gov_text.index / meta / gov_docs_chunks.jsonl）",
    )
    p.add_argument("--question", type=str, required=True, help="details，details：detailsRAPID？")
    p.add_argument("--top_k", type=int, default=8, help="details")
    p.add_argument("--embed_model", type=str, default=DEFAULT_TEXT_EMBED_MODEL, help="details embedding details")
    p.add_argument("--llm", type=str, default=DEFAULT_LLM, help="details")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top_p", type=float, default=0.85)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument(
        "--min_text_chars",
        type=int,
        default=30,
        help="details：details（details . . . details）",
    )
    p.add_argument(
        "--print_hits_only",
        action="store_true",
        help="details（details）",
    )
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    os.environ.setdefault("HF_ENDPOINT", "http<LOCAL_PATH>")
    # Windows details（cp1252/gbk），details UTF-8，details
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

    args = build_argparser().parse_args()
    paths = ArtifactPaths(artifacts_dir=Path(args.artifacts_dir))

    if not paths.chunks_jsonl.exists():
        raise FileNotFoundError(f"details chunks：{paths.chunks_jsonl}")

    LOGGER.info("details chunks（details）...")
    chunks_by_id = load_chunks_by_id(paths.chunks_jsonl)
    LOGGER.info("chunks loaded: %d", len(chunks_by_id))

    q_retr = _expand_query_for_retrieval(str(args.question))
    # details，details，details top_k
    raw_k = max(int(args.top_k) * 6, int(args.top_k) + 10)
    LOGGER.info("details top_k=%d（raw_k=%d）...", int(args.top_k), raw_k)
    hits = search_text_faiss(
        query=q_retr,
        paths=paths,
        top_k=int(raw_k),
        embed_model=str(args.embed_model),
        normalize_embeddings=True,
    )
    hits = enrich_with_chunk_text(hits, chunks_by_id)
    hits = [h for h in hits if not _is_garbage_text(safe_str(h.get("text", "")), min_alnum=int(args.min_text_chars))]
    hits = hits[: int(args.top_k)]

    if not hits:
        print("details（details/embedding details/details）。")
        return

    if args.print_hits_only:
        for h in hits:
            print("=" * 90)
            print(f"rank={h.get('rank')} score={h.get('score'):.4f}")
            print(f"doc_id={h.get('doc_id')}")
            print(f"chunk_id={h.get('chunk_id')}")
            print(f"page={h.get('page')}")
            print(f"raw_path={h.get('raw_path')}")
            print(_truncate(safe_str(h.get('text', '')), 900))
        return

    LOGGER.info("details LLM details：%s", str(args.llm))
    answer = generate_answer(
        question=str(args.question),
        contexts=hits,
        llm_path=str(args.llm),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        repetition_penalty=float(args.repetition_penalty),
    )
    print(answer)


if __name__ == "__main__":
    main()
