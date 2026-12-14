"""Prompt adaptations and decoding settings for the manuscript revision."""

import json


DECODING = {
    'Perception': {'max_new_tokens': 2048, 'do_sample': False},
    'Detection extraction': {'max_new_tokens': 2200, 'do_sample': False, 'repetition_penalty': 1.05},
    'Detection classification': {'max_new_tokens': 2000, 'do_sample': True, 'temperature': 0.25,
                                 'top_p': 0.90, 'repetition_penalty': 1.05},
    'Assessment change': {'max_new_tokens': 400, 'do_sample': True, 'temperature': 0.20,
                          'top_p': 0.90, 'repetition_penalty': 1.05},
    'Assessment scene': {'max_new_tokens': 384, 'do_sample': False},
    'Critic': {'max_new_tokens': 2000, 'do_sample': False, 'repetition_penalty': 1.05},
    'Enough': {'max_new_tokens': 256, 'do_sample': False},
}
OUTPUT_LIMITS = {role: options['max_new_tokens'] for role, options in DECODING.items()}

PERCEPTION_PHASES = {
    'pre-disaster': (
        'Record the visible baseline condition, including any existing wear, damage, staining, surface wetness, '
        'or debris. Describe these observations with their approximate positions.',
        'Describe any visible wear or damage to buildings and structures in the pre-disaster view and give its '
        'approximate position. If none is visible, state that explicitly.',
    ),
    'post-disaster': (
        'Describe the visible condition in the post-disaster view, including any damage, debris, water, or '
        'obstruction. Report each observation with its approximate position. Leave judgments about when a '
        'condition first appeared or what caused it to the paired-view analysis.',
        'Describe any visible damage or deterioration to buildings and structures in the post-disaster view and '
        'give its approximate position. If none is visible, state that explicitly.',
    ),
}

DETECTION_CONTEXT_INSTRUCTION = (
    'Compare the location, season, and time of day for the two views. Consider whether season or lighting '
    'could explain the apparent change. Treat unavailable values as unknown.'
)
COMPONENT_SCORE = (
    '\nAlso provide severity_score, a continuous number from 0 to 1 for the severity of damage that '
    'appeared or worsened in the post-disaster view relative to the pre-disaster view. Assess only the '
    'new damage or additional deterioration. Higher scores indicate more severe damage. '
    'The score is distinct from confidence.'
)
CRITIC_JUDGEMENTS = ('accept', 'revise')


def perception_template(original):
    lines = original.splitlines()
    lines[0] = ('You are a professional street-view annotator. Provide a detailed, objective JSON description of a '
                'single **{{IMAGE_PHASE}} street-view image**. Your description will be compared with the paired view.')
    for index, line in enumerate(lines):
        if line.startswith('2. Even though this is a pre-disaster image'):
            lines[index] = '2. {{PHASE_SPECIFIC_INSTRUCTION}}'
        elif line.startswith('    "existing_minor_issues":'):
            lines[index] = '    "existing_minor_issues": "{{VISIBLE_CONDITION_FIELD_GUIDANCE}}",'
    return '<image>\n' + '\n'.join(lines)


def perception_prompt(original, phase):
    instruction, condition = PERCEPTION_PHASES[phase]
    return (perception_template(original).replace('{{IMAGE_PHASE}}', phase)
            .replace('{{PHASE_SPECIFIC_INSTRUCTION}}', instruction)
            .replace('{{VISIBLE_CONDITION_FIELD_GUIDANCE}}', condition))


def detection_prompt(original, pair_meta):
    pair_meta = pair_meta or {}
    context = {phase: pair_meta.get(f'{phase}_capture_context') or {} for phase in ('pre', 'post')}
    details = json.dumps(context, ensure_ascii=False, indent=2)
    prompt = (f'{original}\n[Pre- and post-disaster capture context]\n{details}\n'
              f'{DETECTION_CONTEXT_INSTRUCTION}\n')
    feedback = pair_meta.get('critic_feedback')
    if feedback:
        prompt += '\n[Critic feedback to consider]\n' + feedback + '\n'
    return prompt


def assessment_prompts(system, user):
    system = system.replace('- notes:', '- severity_score: a number between 0 and 1\n- notes:')
    user = user.replace('one detected building change',
                        'one detected change to a visible scene element, such as a building, road, vegetation, or infrastructure')
    user = user.replace('  "notes": "..."\n', '  "severity_score": 0.0,\n  "notes": "..."\n')
    return system, user + '\n' + COMPONENT_SCORE


def critic_prompts(system, user):
    system = system.replace("['accept', 'revise', 'human_review']", repr(list(CRITIC_JUDGEMENTS)))
    user = user.replace('accept / revise / human_review', 'accept / revise')
    user = user.replace('FACTS (must treat as ground truth):', 'Current Assessment Agent output:')
    return system, user
