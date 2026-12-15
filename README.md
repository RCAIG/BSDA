# Knowledge-augmented zero-shot disaster damage assessment

This repository accompanies *Knowledge-augmented zero-shot disaster damage assessment based on bi-temporal street-view imagery using large vision-language models*. It contains the four-agent inference pipeline and evaluation utilities for the Bi-temporal Street-view Damage Assessment (BSDA) benchmark.

[Request access to BSDA and supporting materials](dataset/README.md)

## Installation

Use Python 3.11 and a CUDA-enabled PyTorch environment for image-pair inference. Install the PyTorch and torchvision builds appropriate for your CUDA version, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Obtain the official [InternVL3.5-8B checkpoint](https://huggingface.co/OpenGVLab/InternVL3_5-8B) in a local directory. The inference entry point also takes a directory of prepared retrieval artifacts.

| Corpus | Expected files |
| --- | --- |
| Normative documents | `gov_docs_chunks.jsonl`, `faiss_gov_text.index`, `faiss_gov_text_meta.jsonl` |
| Historical cases | `street_cases.jsonl`, `street_cases.faiss.index`, `street_cases.faiss_meta.jsonl` |

## Run the image-pair pipeline

The manifest is JSONL with one row per pair. Each row must include `pair_id`, `hazard`, `pre_image`, `post_image`, and an ISO 8601 `post_time` with a UTC offset. Supported hazards are `hurricane`, `tornado`, and `earthquake`. Supply `pre_time`, the site's IANA `time_zone`, `event`, and `site_location` when available. Supply `lat` and `lon` together if the coordinates are available. Ground-truth grades are provided separately for evaluation.

```bash
python -m reproduction.run \
  --manifest /path/to/pairs.jsonl \
  --data-root /path/to/images \
  --model /path/to/InternVL3_5-8B \
  --artifacts /path/to/retrieval-artifacts \
  --output-dir results/full \
  --web-search
```

Relative image paths resolve against `--data-root` or, if omitted, against the manifest's parent directory. Run without `--web-search` for local retrieval only. Supply a new output directory for each run.

The runner uses the manifest's `site_location` by default. To derive locations from coordinates, set `BSDA_NOMINATIM_REVERSE_URL` to the full URL of your Nominatim reverse endpoint, such as `http://localhost:8080/reverse`, and add `--reverse-geocode`. If a lookup fails or coordinates are unavailable, the runner uses `site_location`. Saved manifest locations can be reused across runs.

The runner writes `predictions.jsonl` and `settings.json`. Each successful prediction includes the final grade and confidence, the four agents' outputs, the retrieved evidence, the review rounds, and the elapsed time for the pair. Model loading and warm-up are outside the recorded per-pair timing.

## Inference settings

| Stage | Implementation |
| --- | --- |
| Alignment | Apply alignment when the absolute log aspect-ratio difference exceeds `ln(1.2)`. Use SIFT with a 0.75 Lowe ratio, at least 10 retained matches, and RANSAC with a 5-pixel reprojection threshold, at least 8 inliers, and a 25% minimum inlier ratio. The NCC fallback uses 24 scales from 0.35 to 1.15 and a minimum score of 0.20. |
| Retrieval | Detection and Assessment query both the normative and historical indexes. The Critic queries the normative index locally. The indexes use multilingual MiniLM-L12-v2 and all-MiniLM-L6-v2, respectively. Dense and BM25 scores are min–max normalized and fused with weights of 0.6 and 0.4. The cross-encoder reranks the pooled candidates and supplies up to five evidence items per question. |
| Web evidence | A material gap after a second local retrieval can trigger a web query when public evidence can address it. A page is admitted only when the dated version is verifiably available by the UTC post-image capture time. |
| Assessment and review | The uncertain-change weight is 0.2 and the numerical stabilizer is `1e-8`. The Critic can request up to three revision rounds after the initial assessment. |

The executable decoding settings and role-specific prompts are in [`reproduction/settings.py`](reproduction/settings.py) and the corresponding modules in [`Agents/`](Agents/). Use `reproduction.run` for the paper's image-pair pipeline. The separate [LangGraph command](orchestrator/langgraph/run_revision.py) takes precomputed scene descriptions and has its own revision and Critic retrieval options.

## Evaluate predictions

Prepare a reference CSV with `pair_id,hazard,label`. The damage labels are `minor`, `moderate`, and `severe`.

```bash
python -m reproduction.evaluate \
  --references /path/to/reference-labels.csv \
  --predictions results/full/predictions.jsonl
```

The evaluator reports per-hazard and pooled accuracy, macro precision, macro recall, macro-F1, multiclass MCC, and confusion matrices. Rows contain reference classes and columns contain predicted classes.

## License

The code is available under the [MIT License](LICENSE). Dataset and third-party resources are subject to their respective access and licensing terms.
