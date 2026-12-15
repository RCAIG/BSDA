"""Assess a collection of paired street-view images and write JSONL reports."""

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .settings import DECODING


HAZARDS = {"hurricane", "tornado", "earthquake"}
ARTIFACT_FILES = (
    "faiss_gov_text.index",
    "faiss_gov_text_meta.jsonl",
    "gov_docs_chunks.jsonl",
    "street_cases.faiss.index",
    "street_cases.faiss_meta.jsonl",
    "street_cases.jsonl",
)


def read_pairs(manifest: Path, data_root: Path) -> list[dict]:
    pairs = []
    seen = set()
    with manifest.open(encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("each line must contain a JSON object")
                pair_id = str(row["pair_id"]).strip()
                hazard = str(row["hazard"]).strip().lower()
                if not pair_id or pair_id in seen:
                    raise ValueError("pair_id must be nonempty and unique")
                if hazard not in HAZARDS:
                    raise ValueError(f"hazard must be one of {', '.join(sorted(HAZARDS))}")
                for field in ("pre_image", "post_image"):
                    image = (data_root / row[field]).resolve()
                    if not image.is_file():
                        raise ValueError(f"{field} is missing: {image}")
                    row[field] = str(image)
                if row["pre_image"] == row["post_image"]:
                    raise ValueError("pre_image and post_image must be distinct files")
                row["time_zone"] = str(row.get("time_zone") or "UTC")
                zone = ZoneInfo(row["time_zone"])
                post = datetime.fromisoformat(row["post_time"])
                if post.utcoffset() is None:
                    raise ValueError("post_time must include a UTC offset")
                row["post_time"] = post.astimezone(timezone.utc).isoformat()
                pre = row.get("pre_time") or ""
                if "T" in pre:
                    pre_stamp = datetime.fromisoformat(pre)
                    if pre_stamp.utcoffset() is None:
                        pre_stamp = pre_stamp.replace(tzinfo=zone)
                    if pre_stamp >= post:
                        raise ValueError("pre_time must precede post_time")
                    pre = pre_stamp.isoformat()
                row["pre_time"] = pre
                coords = (row.get("lat"), row.get("lon"))
                if any(value is not None for value in coords):
                    if any(value is None for value in coords):
                        raise ValueError("lat and lon must be supplied together")
                    lat, lon = map(float, coords)
                    if not (math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180):
                        raise ValueError("invalid camera coordinates")
                    row.update(lat=lat, lon=lon)
                row.update(
                    pair_id=pair_id, hazard=hazard,
                    event=str(row.get("event") or hazard),
                    site_location=str(row.get("site_location") or ""),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{manifest}:{lineno}: {error}") from error
            seen.add(pair_id)
            pairs.append(row)
    if not pairs:
        raise ValueError(f"No image pairs in {manifest}.")
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Image-pair manifest in JSONL format")
    parser.add_argument("--data-root", type=Path, help="Base directory for relative image paths")
    parser.add_argument("--model", type=Path, required=True, help="Local InternVL3.5 checkpoint")
    parser.add_argument("--artifacts", type=Path, required=True, help="Directory containing prepared RAG artifacts")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for reports and run settings")
    parser.add_argument("--web-search", action=argparse.BooleanOptionalAction, default=False, help="Enable dated web evidence")
    parser.add_argument("--reverse-geocode", action=argparse.BooleanOptionalAction, default=False,
                        help="Resolve coordinates through the geocoder at BSDA_NOMINATIM_REVERSE_URL")
    parser.add_argument("--max-revisions", type=int, default=3)
    args = parser.parse_args()

    if args.max_revisions < 0:
        parser.error("--max-revisions must be nonnegative")
    if args.reverse_geocode:
        from Agents.tools.reverse_geocode import configured_reverse_url

        try:
            configured_reverse_url()
        except ValueError as error:
            parser.error(str(error))
    if args.output_dir.exists():
        parser.error("--output-dir already exists; provide a new directory")
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local checkpoint containing config.json")
    missing = [name for name in ARTIFACT_FILES if not (args.artifacts / name).is_file()]
    if missing:
        parser.error(f"missing RAG artifacts: {', '.join(missing)}")
    try:
        pairs = read_pairs(args.manifest, args.data_root or args.manifest.parent)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from .pipeline import AssessmentWorkflow

    workflow = AssessmentWorkflow(
        args.model.resolve(), args.artifacts.resolve(), args.output_dir.resolve(),
        geocode=args.reverse_geocode,
    )
    workflow.warmup()
    args.output_dir.mkdir(parents=True)
    settings = {
        "checkpoint": args.model.resolve().name, "pair_count": len(pairs),
        "web_search": args.web_search, "reverse_geocode": args.reverse_geocode,
        "max_revisions": args.max_revisions, "decoding": DECODING,
    }
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    failed = 0
    output = args.output_dir / "predictions.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for pair in pairs:
            trace = []
            started = time.perf_counter()
            record = {"pair_id": pair["pair_id"], "hazard": pair["hazard"]}
            try:
                perception = workflow.perceive(pair)
                perception, detection, assessment, critic, rounds = workflow.reasoning(
                    pair, perception, args.web_search, trace, max_revisions=args.max_revisions,
                )
                record.update(
                    status="ok", predicted_damage_level=assessment["overall_area_damage_level"],
                    confidence=assessment["overall_area_confidence"], perception=perception,
                    detection=detection, assessment=assessment, critic=critic, review_rounds=rounds,
                )
                record.update(seconds=time.perf_counter() - started, evidence_trace=trace)
                line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            except Exception as error:
                failed += 1
                message = f"{type(error).__name__}: {error}"
                print(f"{pair['pair_id']}: {message}", file=sys.stderr)
                line = json.dumps({
                    "pair_id": pair["pair_id"], "hazard": pair["hazard"], "status": "error",
                    "error": message, "seconds": time.perf_counter() - started,
                }, ensure_ascii=False)
            stream.write(line + "\n")
            stream.flush()
    print(f"Wrote {len(pairs)} records to {output} ({failed} failed).")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
