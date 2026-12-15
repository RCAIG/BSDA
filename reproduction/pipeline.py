"""Four-agent assessment from a manifest of paired street-view images."""

import json
import math
import re
import sys
import time
from datetime import datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from .evidence import (
    CROSS_ENCODER, ENOUGH_SYSTEM, EPSILON, LEVELS, MAX_REVISIONS, TOP_K,
    UNCERTAIN_WEIGHT, EvidenceProtocol, json_object, restore_detection_changes, weighted_damage,
)
from .settings import (
    CRITIC_JUDGEMENTS, DECODING, OUTPUT_LIMITS, assessment_prompts, critic_prompts,
    detection_prompt, perception_prompt,
)


SCENE_SYSTEM = (
    "You are the Assessment Agent establishing the overall visible scene damage grade. "
    "Use the weighted mean of per-change severity scores from Eq. (4), the descriptions of the observed "
    "changes, and their cited retrieved evidence. Use the weighted mean as a summary without inventing "
    "grade thresholds. Consider the dominant impact on critical assets and overall scene functionality, "
    "including buildings and infrastructure. If the evidence is incomplete, state uncertainty. "
    "Use any Critic feedback only to reassess the evidence. Return exactly one JSON object with "
    "predicted_damage_level (minor, moderate, or severe), confidence (0 to 1), and reasoning_summary (English)."
)
DETECTION_ID_FORMAT = ("\nReturn a compact JSON object with the three requested arrays. Place only existing change ID strings in each array. "
                       "Do not copy the change objects, descriptions, cited text, or evidence. Assign each candidate ID to exactly one array. "
                       'Example format: {"confirmed_disaster_damage":["chg_001"],"likely_pseudo_change":["chg_002"],"uncertain":[]}. '
                       'Use only IDs present in the supplied change entries and return no other fields.')


def iso_local(stamp, zone):
    if not stamp or 'T' not in stamp:
        return stamp
    return datetime.fromisoformat(stamp).astimezone(ZoneInfo(zone)).isoformat()


def as_chunk(hit, kind):
    meta = hit.get('meta') or {}
    return {'text': hit.get('text') or '',
            'source': str(hit.get('source_title') or hit.get('case_title') or hit.get('source') or meta.get('title') or kind),
            'id': hit.get('id') or meta.get('chunk_id') or meta.get('doc_id'), 'kind': kind}


def numeric_field(data, key):
    value = data.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Missing or invalid {key}')
    return float(value)


def parse_assessment_response(raw, numeric):
    value = json_object(raw)
    if not value or value.get('predicted_damage_level') not in LEVELS:
        raise ValueError('Invalid Assessment JSON or severity level')
    for field in numeric:
        value[field] = numeric_field(value, field)
    return value


class AssessmentWorkflow:
    def __init__(self, model_path, artifacts, run_dir, *, geocode=False):
        agents_root = Path(__file__).resolve().parents[1] / 'Agents'
        if str(agents_root) not in sys.path:
            sys.path.insert(0, str(agents_root))
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        from sentence_transformers import CrossEncoder
        from shared_llm import get_shared_llm
        from AssessmentAgent import rag as assessment_rag
        from CriticAgent import critic_agent_ragws
        from DetectionAgent.detection_agent_ragws import DetectionAgentRAGWS
        from DetectionAgent.rag import DamageFeatureRAG
        from PerceptionAgent import perception_agent_agentic

        self.torch, self.np, self.image = torch, np, Image
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        self.tokenizer, self.model, _ = get_shared_llm(str(model_path))
        self.model.eval()
        if not all(hasattr(self.model, attr) for attr in ('chat', 'system_message', 'vision_model')):
            raise ValueError('The image-pair workflow requires an InternVL3.5 vision-language checkpoint.')
        self.default_system = self.model.system_message
        self.profile = []
        self.vision = next(self.model.vision_model.parameters())
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.protocol = EvidenceProtocol(self.generate, CrossEncoder(CROSS_ENCODER, device='cpu'))
        artifacts = str(artifacts)
        assessment_rag.RAG_ARTIFACTS_DIR = artifacts
        self.assessment_rag = assessment_rag
        self.detection_rag = DamageFeatureRAG(artifacts_dir=artifacts, corpus='gov')
        owner = self

        class Detection(DetectionAgentRAGWS):
            def _build_classification_prompt(self, enriched_changes, *, pair_meta=None):
                base = super()._build_classification_prompt(enriched_changes, pair_meta=pair_meta)
                return detection_prompt(base, pair_meta)

            def _generate_llm(self, system_prompt, user_prompt, *, max_new_tokens=None, **kwargs):
                from DetectionAgent.detection_agent_ragws import _extract_json_object

                if 'change extraction assistant' in system_prompt:
                    stage = 'Detection extraction'
                    raw = owner.generate(system_prompt, user_prompt, max_new_tokens=max_new_tokens or OUTPUT_LIMITS[stage], stage=stage)
                    parsed = _extract_json_object(raw)
                    if not isinstance(parsed, dict) or not isinstance(parsed.get('changes'), list):
                        raise ValueError(f'Invalid Detection extraction JSON: {raw[:400]}')
                    return raw
                if getattr(self, 'current_changes', None):
                    stage = 'Detection classification'
                    prompt = user_prompt + DETECTION_ID_FORMAT
                    for retry in range(2):
                        request = prompt if not retry else prompt + '\nThe previous response was invalid. Begin with { and return the three ID arrays only.'
                        raw = owner.generate(system_prompt, request, max_new_tokens=max_new_tokens or OUTPUT_LIMITS[stage], stage=stage)
                        restored = restore_detection_changes(_extract_json_object(raw), self.current_changes)
                        if restored is not None:
                            return json.dumps(restored, ensure_ascii=False)
                    raise ValueError(f'Invalid Detection classification JSON after one compact repair: {raw[:500]}')
                return owner.generate(system_prompt, user_prompt, max_new_tokens=max_new_tokens or 200, repetition_penalty=1.05)

            def enrich_changes_with_rag(self, changes, *, pair_meta=None):
                enriched = []
                for change in changes:
                    query = ' '.join([
                        self.hazard_type, str(change.get('component') or ''),
                        str(change.get('change_description') or ''),
                    ])
                    evidence = owner.retrieve('Detection', query, owner.detection_search)
                    enriched.append(dict(change, rag_hits=evidence))
                return enriched

            def classify_with_rag(self, enriched_changes, *, pair_meta=None):
                self.current_changes = {x['id']: x for x in enriched_changes}
                try:
                    return super().classify_with_rag(enriched_changes, pair_meta=pair_meta)
                finally:
                    self.current_changes = {}

        self.detector = Detection(model_path=str(model_path), rag=self.detection_rag,
                                  max_new_tokens_step1=OUTPUT_LIMITS['Detection extraction'],
                                  max_new_tokens_step3=OUTPUT_LIMITS['Detection classification'])
        self.critic = critic_agent_ragws.CriticAgentRAGWS(use_rag=True, use_llm=True, rag_top_k=TOP_K)

        def critic_retrieve(query, **kwargs):
            chunks = self.retrieve('Critic', query, self.government_search)
            return SimpleNamespace(chunks=chunks, source='internal+web' if any(x['kind'] == 'web' for x in chunks) else 'internal',
                                   web_search_triggered=any(chunk['kind'] == 'web' for chunk in chunks), attempts=1,
                                   evaluation=SimpleNamespace(score=None, reason='see structured evidence trace'))

        self.critic._ragws = SimpleNamespace(retrieve=critic_retrieve)
        def run_critic_prompt(system, user):
            system, user = critic_prompts(system, user)
            for retry in range(2):
                prompt = user if not retry else user + '\nReturn valid JSON with overall_judgement set to accept or revise.'
                raw = self.generate(system, prompt, max_new_tokens=OUTPUT_LIMITS['Critic'], stage='Critic')
                decision = critic_agent_ragws._extract_json_object(raw)
                if isinstance(decision, dict) and decision.get('overall_judgement') in CRITIC_JUDGEMENTS:
                    return raw
            raise ValueError(f'Invalid Critic JSON after one repair: {raw[:400]}')

        self.critic = critic_agent_ragws.CriticAgentRAGWS(
            use_rag=True, use_llm=True, rag_top_k=TOP_K, generate_fn=run_critic_prompt,
        )
        self.critic._ragws = SimpleNamespace(retrieve=critic_retrieve)

        self.run_dir = Path(run_dir)
        self.geocode = geocode

    def generate(self, system, prompt, *, max_new_tokens, repetition_penalty=1.0, stage=None):
        started = time.perf_counter()
        self.model.system_message = system
        options = {'do_sample': False, 'repetition_penalty': repetition_penalty}
        role = stage or ('Enough' if system == ENOUGH_SYSTEM else 'Detection')
        options.update(DECODING.get(role, {}))
        options['max_new_tokens'] = max_new_tokens
        with self.torch.inference_mode():
            raw = self.model.chat(self.tokenizer, None, prompt, options, verbose=False)
        generation_seconds = time.perf_counter() - started
        output_tokens = len(self.tokenizer.encode(raw, add_special_tokens=False))
        self.profile.append({'role': role, 'seconds': generation_seconds, 'output_tokens': output_tokens,
                             'output_limit': max_new_tokens})
        return raw

    def warmup(self):
        """Initialize model kernels, retrieval indices and encoders outside pair timings."""
        self.generate('Output a JSON object.', 'Output exactly {"ready": true}.', max_new_tokens=32)
        image = self.torch.zeros((1, 3, 448, 448), device=self.vision.device, dtype=self.vision.dtype)
        self.model.system_message = self.default_system
        with self.torch.inference_mode():
            self.model.chat(self.tokenizer, image, '<image>\nReturn one word.',
                            {'max_new_tokens': 8, 'do_sample': False}, verbose=False)
        query = 'building roof structure damage severity criterion'
        detection = self.detection_search(query, TOP_K)
        assessment = self.assessment_search(query, TOP_K)
        if not detection or not assessment:
            raise RuntimeError('Local retrieval returned no evidence during warm-up')
        self.protocol.rank(query, detection + assessment)
        self.protocol.score_cache.clear()
        if self.vision.device.type == 'cuda':
            self.torch.cuda.synchronize(self.vision.device)

    def prepare_pixels(self, path):
        with self.image.open(path) as original:
            image = original.convert('RGB')
            width, height = image.size
            ratios = sorted({(cols, rows) for cols in range(1, 7) for rows in range(1, 7) if cols * rows <= 6},
                            key=lambda item: (item[0] * item[1], item))
            cols, rows = min(ratios, key=lambda item: (abs(width / height - item[0] / item[1]),
                                                       -(item[0] * item[1]) if width * height > 448 * 448 * item[0] * item[1] / 2 else item[0] * item[1]))
            grid = image.resize((cols * 448, rows * 448), self.image.Resampling.BICUBIC)
            tiles = [grid.crop((x * 448, y * 448, (x + 1) * 448, (y + 1) * 448))
                     for y in range(rows) for x in range(cols)]
            if len(tiles) > 1:
                tiles.append(image.resize((448, 448), self.image.Resampling.BICUBIC))
        tensors = [self.torch.from_numpy(self.np.array(tile)).permute(2, 0, 1).float() / 255 for tile in tiles]
        return self.torch.stack([(t - self.mean) / self.std for t in tensors]).to(self.vision.device, dtype=self.vision.dtype)

    @staticmethod
    def perception_request(phase, feedback):
        from PerceptionAgent.main import build_single_image_prompt

        prompt = perception_prompt(build_single_image_prompt(), phase)
        if feedback:
            prompt += '\nRecheck the visible scene for the relevant observations raised by this Critic feedback. Preserve the JSON schema.\n' + feedback
        return prompt

    @staticmethod
    def parse_perception(raw, path):
        from PerceptionAgent.main import try_parse_json_loose

        value = try_parse_json_loose(raw)
        if not isinstance(value, dict) or not value:
            raise ValueError(f'Invalid Perception JSON for {path.name}: {raw[:400]}')
        return value

    def describe(self, path, *, feedback=None, phase='pre-disaster'):
        pixels = self.prepare_pixels(path)
        self.model.system_message = self.default_system
        prompt = self.perception_request(phase, feedback)
        with self.torch.inference_mode():
            raw = self.model.chat(self.tokenizer, pixels, prompt,
                                  {'max_new_tokens': OUTPUT_LIMITS['Perception'], 'do_sample': False}, verbose=False)
        return self.parse_perception(raw, path)

    def detection_search(self, query, top_k):
        normative = [as_chunk(hit, 'normative') for hit in self.detection_rag.search(query, top_k=top_k)]
        return normative + self.historical_search(query, top_k)

    def government_search(self, query, top_k):
        return [as_chunk(hit, 'normative') for hit in self.assessment_rag.search_gov_rules(query, top_k=top_k)]

    def historical_search(self, query, top_k):
        return [
            as_chunk(hit, 'historical')
            for hit in self.assessment_rag.search_history_cases(query, top_k=top_k)
        ]

    def assessment_search(self, query, top_k):
        return self.government_search(query, top_k) + self.historical_search(query, top_k)

    def retrieve(self, agent, query, local_search):
        started = time.perf_counter()
        result = self.protocol.retrieve(
            agent, query, local_search, self.context, self.web_enabled, self.trace,
        )
        self.trace.append({'type': 'retrieval_time', 'agent': agent, 'seconds': time.perf_counter() - started})
        return result

    def perceive(self, pair, feedback=None):
        from PerceptionAgent.perception_agent_agentic import PerceptionAgentAgentic, _infer_season
        from tools.image_alignment import check_image_pair_alignment, match_and_crop_pre_to_post

        pair_key = sha256(str(pair['pair_id']).encode('utf-8')).hexdigest()[:20]
        folder = self.run_dir / 'crops' / pair_key
        pre_image = Path(pair['pre_image'])
        post_image = Path(pair['post_image'])
        phases = iter(('pre-disaster', 'post-disaster'))

        def describe(path):
            return self.describe(path, feedback=feedback, phase=next(phases))

        def align(pre, post):
            result = match_and_crop_pre_to_post(pre, post, folder)
            return result | {'aligned_post_path': str(post)}

        result = PerceptionAgentAgentic(
            describe_fn=describe,
            quality_check_fn=check_image_pair_alignment,
            align_fn=align,
        ).run(
            pre_image=pre_image,
            post_image=post_image,
            pre_time=iso_local(pair['pre_time'], pair['time_zone']),
            post_time=iso_local(pair['post_time'], pair['time_zone']),
            lat=pair.get('lat'),
            lon=pair.get('lon'),
            geocode=self.geocode,
        )
        if re.fullmatch(r'\d{4}-\d{2}', pair.get('pre_time') or ''):
            month = datetime.strptime(pair['pre_time'], '%Y-%m')
            result['pre_description']['capture_context'].update(
                season=_infer_season(month, pair.get('lat')), day_part='unknown', date_precision='month',
            )
        for phase in ('pre_description', 'post_description'):
            context = result[phase]['capture_context']
            if not context.get('location'):
                context['location'] = pair['site_location']
        return result

    def assessment_requests(self, detected, feedback, scene_evidence):
        from AssessmentAgent.assessment_agent import SYSTEM_PROMPT, _build_query_text, _build_user_prompt

        for tier, changes in (('confirmed_disaster_damage', detected.get('confirmed_disaster_damage', [])),
                              ('uncertain', detected.get('uncertain', []))):
            for change in changes:
                query = _build_query_text(change, hazard_type=self.context['hazard'])
                if feedback:
                    query += ' Review question: ' + feedback
                evidence = self.retrieve('Assessment', query, self.assessment_search)
                scene_evidence.extend(evidence)
                prompt = _build_user_prompt(change=change, gov_rules=[x for x in evidence if x['kind'] != 'historical'],
                                            history_cases=[x for x in evidence if x['kind'] == 'historical'], detection_tier=tier)
                system, prompt = assessment_prompts(SYSTEM_PROMPT, prompt)
                if feedback:
                    prompt += '\nCritic feedback to consider: ' + feedback
                yield tier, change, system, prompt

    def assessment_responses(self, requests):
        for tier, change, system, prompt in requests:
            assessment = self.object_response(system, prompt, 'Assessment change', ('confidence', 'severity_score'))
            yield {'tier': tier, 'change': change, 'assessment': assessment}

    def assess(self, detected, feedback):
        scene_evidence = []
        groups = {'confirmed_disaster_damage': [], 'uncertain': []}
        requests = self.assessment_requests(detected, feedback, scene_evidence)
        for assessment in self.assessment_responses(requests):
            groups[assessment['tier']].append(assessment)
        confirmed, uncertain = groups['confirmed_disaster_damage'], groups['uncertain']
        score = weighted_damage([x['assessment']['severity_score'] for x in confirmed],
                                [x['assessment']['severity_score'] for x in uncertain])
        ranking_query = f"{self.context['hazard']} overall scene damage grading " + ' '.join(
            str(x['change'].get('change_description') or '') for x in confirmed + uncertain)
        evidence = self.protocol.rank(ranking_query, scene_evidence)
        summary = self.object_response(SCENE_SYSTEM, json.dumps({'hazard': self.context['hazard'], 'weighted_score': score,
            'uncertain_weight': UNCERTAIN_WEIGHT, 'confirmed': confirmed, 'uncertain': uncertain, 'evidence': evidence,
            'critic_feedback': feedback}, ensure_ascii=False), 'Assessment scene', ('confidence',))
        grade, confidence, reason = (summary['predicted_damage_level'], summary['confidence'], summary.get('reasoning_summary', ''))
        return {'overall_area_damage_level': grade, 'overall_damage_level': grade, 'overall_area_confidence': confidence,
                'overall_area_reasoning': reason, 'overall_confidence': confidence, 'overall_reasoning': reason,
                'weighted_score': score, 'per_change_assessments': confirmed, 'uncertain_change_assessments': uncertain,
                '_meta': {'hazard_type': self.context['hazard'], 'uncertain_weight': UNCERTAIN_WEIGHT, 'epsilon': EPSILON}}

    def object_response(self, system, user, stage, numeric):
        error = None
        for retry in range(2):
            request = user if not retry else user + '\nCheck every numeric output field and return valid JSON.'
            raw = self.generate(system, request, max_new_tokens=OUTPUT_LIMITS[stage], stage=stage)
            try:
                return parse_assessment_response(raw, numeric)
            except ValueError as exc:
                error = f'{exc}: {raw[:400]}'
        raise ValueError(error)

    def reasoning(self, pair, perception, web_enabled, trace, *, max_revisions=MAX_REVISIONS):
        self.trace, self.web_enabled = trace, web_enabled
        self.profile = []
        self.protocol.score_cache.clear()
        self.context = pair | {'location': self.location(perception, pair),
                               'web_location': self.web_location(perception, pair)}
        self.detector.hazard_type = pair['hazard']
        feedback, redo, rounds = '', {'Detection', 'Assessment'}, []
        for revision in range(max_revisions + 1):
            if 'Perception' in redo:
                perception = self.perceive(pair, feedback)
                self.context['location'] = self.location(perception, pair)
                self.context['web_location'] = self.web_location(perception, pair)
            pre, post = (perception[key] for key in ('pre_description', 'post_description'))
            if {'Perception', 'Detection'} & redo:
                meta = {'location': self.context['location'], 'event': pair['event'], 'pair_id': pair['pair_id'],
                        'pre_capture_context': pre.get('capture_context', {}),
                        'post_capture_context': post.get('capture_context', {})}
                if feedback:
                    meta['critic_feedback'] = feedback
                detected = self.detector.run(json.dumps(pre, ensure_ascii=False), json.dumps(post, ensure_ascii=False), pair_meta=meta)
                if detected.get('_parse_failed'):
                    raise ValueError('Detection classification returned invalid JSON')
            assessed = self.assess(detected, feedback)
            # Critic retrieves its own supporting passages. For QC, pass the canonical
            # Detection buckets once and keep intermediate retrieval logs out of its prompt.
            qc_detection = {key: detected.get(key, []) for key in
                            ('confirmed_disaster_damage', 'likely_pseudo_change', 'uncertain')}
            qc_detection['hazard_type'] = pair['hazard']
            qc_assessment = {key: value for key, value in assessed.items()
                             if key not in ('overall_damage_level', 'overall_confidence', 'overall_reasoning')}
            reviewed = self.critic.run(perception_output={'pre_scene': pre, 'post_scene': post},
                                       detection_output=qc_detection, assessment_output=qc_assessment)
            judgement = reviewed.get('overall_judgement')
            if judgement not in CRITIC_JUDGEMENTS:
                raise ValueError(f'Invalid Critic decision for revised protocol: {judgement!r}')
            issues = reviewed.get('detected_issues') or []
            rounds.append({'round': revision, 'judgement': judgement, 'grade': assessed['overall_area_damage_level'],
                           'weighted_score': assessed['weighted_score'], 'issues': issues})
            if judgement == 'accept' or revision == max_revisions:
                return perception, detected, assessed, reviewed, rounds
            redo = {item for issue in issues for item in (issue.get('related_agents') or [])
                    if item in ('Perception', 'Detection', 'Assessment')} or {'Assessment'}
            feedback = json.dumps(issues, ensure_ascii=False)[:2400]

    @staticmethod
    def location(perception, pair):
        return perception.get('post_description', {}).get('capture_context', {}).get('location') or pair['site_location']

    @staticmethod
    def web_location(perception, pair):
        address = perception.get('_agentic_meta', {}).get('location_context', {}).get('address') or {}
        town = next((address[key] for key in ('city', 'town', 'village', 'municipality', 'hamlet') if address.get(key)), '')
        region = address.get('state') or address.get('province') or address.get('country') or ''
        return ' '.join(dict.fromkeys(value for value in (town, region) if value)) if town else pair['site_location']
