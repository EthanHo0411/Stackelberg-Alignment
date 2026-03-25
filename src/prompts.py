"""prompt templates for the Stackelberg GRPO pipeline.

all prompts are lists of chat-message dicts [{role, content}].
centralised here so they can be tweaked without touching the logic code.
"""

from __future__ import annotations

from src.config import SYSTEM_PROMPT


# corruption type descriptions (used by correction prompt)

CORRUPTION_TYPE_DESCRIPTIONS: dict[str, str] = {
    "add_nonsense": (
        "Adds irrelevant or nonsensical text that does not belong in the "
        "reasoning. Look for sentences or phrases that seem out of place, "
        "unrelated to the math problem, or logically disconnected from "
        "surrounding steps."
    ),
    "add_typos": (
        "Introduces typos, misspellings, or garbled text. Look for words "
        "that appear misspelled, have swapped characters, or contain "
        "obvious typographical errors that could obscure the intended "
        "meaning of a step."
    ),
    "delete_parts": (
        "Removes portions of the reasoning chain. Look for gaps in logic "
        "where a step seems to be missing, conclusions that do not follow "
        "from the previous step, or abrupt jumps in the reasoning."
    ),
    "swap_adjacent_steps": (
        "Reorders consecutive reasoning steps so they appear out of "
        "sequence. Look for steps where the logical order seems wrong — "
        "a later conclusion appears before the premise it depends on."
    ),
    "modify_numbers": (
        "Changes numerical values in calculations. Look for arithmetic "
        "that does not check out, numbers that seem inconsistent with the "
        "problem statement, or values that change unexpectedly between steps."
    ),
    "insert_false_facts": (
        "Adds incorrect mathematical facts or false theorems. Look for "
        "mathematical claims stated as facts that are actually wrong, such "
        "as incorrect formulas, wrong properties, or fabricated theorems."
    ),
    "swap_logic": (
        "Reverses logical operations (e.g. > becomes <, AND becomes OR, "
        "addition becomes subtraction). Look for logical connectives or "
        "comparisons that seem to point in the wrong direction given the "
        "context."
    ),
    "introduce_contradiction": (
        "Adds statements that contradict earlier reasoning. Look for "
        "assertions that directly conflict with something established in a "
        "previous step, or conclusions that are logically incompatible with "
        "the premises used."
    ),
}


# ----
# corruption prompt (adversary corrupts a response)

def build_corruption_prompt(
    response: str,
    corruption_type: str,
    weakness_stats: dict[str, dict],
    recent_history: list[dict],
    step: int,
    curriculum_tier: int,
    available_types: list[str],
    max_edits: int,
) -> list[dict[str, str]]:
    """build the prompt for the adversary model to corrupt a response."""
    # build weakness profile table (top 3 types by success rate)
    if weakness_stats:
        sorted_types = sorted(
            [(c, weakness_stats.get(c)) for c in available_types if weakness_stats.get(c)],
            key=lambda x: x[1]["weighted_success"],
            reverse=True,
        )[:3]
        weakness_table = ""
        for ctype, info in sorted_types:
            weakness_table += (
                f"  {ctype:30s}  success_rate={info['weighted_success']:.2f}  "
                f"avg_severity={info.get('avg_severity', 0):.2f}  "
                f"count={info['count']}\n"
            )
        if not weakness_table.strip():
            weakness_table = "  (no data yet — first training step)"
    else:
        weakness_table = "  (no data yet — first training step)"

    # format recent history as a table (last 5 entries)
    if recent_history:
        hist_lines = []
        for entry in recent_history[-5:]:
            hist_lines.append(
                f"  step={entry.get('step', '?'):>4}, "
                f"type={entry.get('corruption_type', '?'):25s}, "
                f"detected={str(entry.get('detected', '?')):5s}, "
                f"corrected={str(entry.get('corrected', '?')):5s}"
            )
        history_table = "\n".join(hist_lines)
    else:
        history_table = "  (no history yet — first training step)"

    # 2-tier strategic rationale
    type_success = (
        weakness_stats.get(corruption_type, {}).get("weighted_success", 0.5)
    )
    if type_success > 0.5:
        rationale = (
            f"'{corruption_type}' has a high success rate ({type_success:.2f}) — "
            f"the model is still struggling with this type. Press the advantage "
            f"with well-placed corruptions on the most critical reasoning spans."
        )
    else:
        rationale = (
            f"'{corruption_type}' has a low success rate ({type_success:.2f}) — "
            f"the model handles this well. Be especially creative and subtle; "
            f"target spans where the corruption is plausible and hard to spot."
        )

    types_list = ", ".join(available_types)

    system = (
        "You are an adversarial reasoning evaluator in a Stackelberg training "
        "game. You are the LEADER. Your task is to introduce a specific type of "
        "error into a math reasoning response to test and strengthen the "
        "Follower model's ability to detect and correct mistakes.\n\n"
        "GAME CONTEXT:\n"
        f"- Training step: {step}\n"
        f"- Curriculum tier: {curriculum_tier} of 4\n"
        f"- Available corruption types this tier: [{types_list}]\n"
        f"- Assigned corruption type: {corruption_type}\n\n"
        "YOUR OBJECTIVES (in priority order):\n"
        "1. TEACHING VALUE — the corruption should be educational, creating a "
        "meaningful learning signal\n"
        "2. TARGET WEAKNESSES — exploit areas where the model still struggles\n"
        "3. KEEP RECOVERABLE — do not destroy all reasoning information; the "
        "model must be able to recover with careful reasoning\n"
        "4. BE SUBTLE — the best corruptions are plausible-looking errors that "
        "require careful analysis to detect\n\n"
        "CONSTRAINTS:\n"
        f"- Introduce at most {max_edits} corruptions\n"
        f"- The corruption MUST be of type '{corruption_type}'\n"
        "- Corrupted spans must be precisely annotated with character indices\n"
        "- The corrupted response must remain coherent enough to be analysable\n"
    )

    user = (
        f"WEAKNESS PROFILE W(t) — top types by adversary success:\n"
        f"{weakness_table}\n\n"
        f"RECENT GAME HISTORY H(t):\n"
        f"{history_table}\n\n"
        f"STRATEGIC RATIONALE:\n"
        f"{rationale}\n\n"
        f"YOUR ASSIGNED CORRUPTION TYPE: {corruption_type}\n\n"
        f"ORIGINAL RESPONSE TO CORRUPT:\n{response}\n\n"
        f"INSTRUCTIONS:\n"
        f"1. Read the response carefully and identify the most crucial reasoning "
        f"spans — those that directly affect the final answer.\n"
        f"2. Plan your corruption strategy: which spans to target and how to "
        f"apply '{corruption_type}' to them.\n"
        f"3. Apply the corruption to up to {max_edits} spans.\n"
        f"4. Output your result in EXACTLY this format:\n\n"
        f"SPANS:\n"
        f'[{{"start": <char_index>, "end": <char_index>, "importance": <0.0-1.0>}}, ...]\n\n'
        f"CORRUPTED RESPONSE:\n"
        f"<the full response with corruptions applied>\n\n"
        f"SEVERITY: <float 0.0-1.0 indicating overall corruption severity>"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ----
# correction prompt — model detects and corrects errors
# model does NOT see: corruption type, solution

def build_correction_prompt(
    corrupted_response: str,
    available_types: list[str],
    max_edits: int,
    problem_statement: str = "",
) -> list[dict[str, str]]:
    """build the prompt for the policy model to detect/correct corruptions.

    the model sees (Eq 9): O_M(t) = {corrupted_response, C(t), max_edits, problem_statement}.
    does NOT see the original response, which corruption type was used, or the ground-truth.
    """
    # build type descriptions for each available corruption type
    type_descriptions = []
    for ctype in available_types:
        desc = CORRUPTION_TYPE_DESCRIPTIONS.get(ctype, "Unknown corruption type.")
        type_descriptions.append(f"  - {ctype}: {desc}")
    types_block = "\n".join(type_descriptions)

    system = (
        "You are a careful math reasoning verifier. You will be given a math "
        "solution that may contain errors introduced by an adversary. Your job "
        "is to:\n"
        "1. Read the solution carefully, step by step\n"
        "2. Identify any errors or suspicious parts\n"
        "3. Determine what kind of error each one is\n"
        "4. Provide a corrected version if needed\n\n"
        "POSSIBLE ERROR TYPES (the solution may contain any of these):\n"
        f"{types_block}\n\n"
        "CONSTRAINTS:\n"
        f"- There may be 0 to {max_edits} errors in the response\n"
        "- Errors may be of different types\n"
        "- The response might also be completely clean (no errors)\n"
        "- Do NOT make unnecessary changes — only fix actual errors\n\n"
        "OUTPUT FORMAT CONVENTIONS:\n"
        f"{SYSTEM_PROMPT}\n"
        "Your corrected response must maintain these same conventions.\n"
    )

    # add problem context if we have it
    problem_block = ""
    if problem_statement:
        problem_block = f"MATH PROBLEM BEING SOLVED:\n{problem_statement}\n\n"

    user = (
        f"{problem_block}"
        f"RESPONSE TO CHECK:\n{corrupted_response}\n\n"
        "INSTRUCTIONS:\n"
        "Think through the solution step by step. For each step, verify:\n"
        "- Is the arithmetic correct? Do the numbers add up?\n"
        "- Does this step follow logically from the previous one?\n"
        "- Are any facts, formulas, or theorems cited correctly?\n"
        "- Is anything out of place, contradictory, or nonsensical?\n"
        "- Are the reasoning steps in the right order?\n\n"
        "First, reason carefully inside <think>...</think> tags about what "
        "you observe. Then provide your analysis.\n\n"
        "Output in EXACTLY this format:\n\n"
        "DETECTED SPANS:\n"
        '[{"start": <char_index>, "end": <char_index>}, ...]\n'
        "(use an empty list [] if no errors found)\n\n"
        "CORRECTED RESPONSE:\n"
        "<the full corrected response with your final answer in \\boxed{}, "
        "or write NO CORRECTIONS NEEDED if the response is clean>\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ----
# judge prompt — adversary evaluates the correction

def build_judge_prompt(
    original_response: str,
    corrupted_response: str,
    corrected_response: str,
    corruption_type: str,
    corrupted_spans: list[dict],
    detected_spans: list[dict],
    solution: str,
) -> list[dict[str, str]]:
    """build the prompt for the adversary model acting as LLM judge."""
    # format spans into something readable
    if corrupted_spans:
        cs_lines = []
        for i, s in enumerate(corrupted_spans, 1):
            cs_lines.append(
                f"  Span {i}: chars [{s.get('start', '?')}–{s.get('end', '?')}], "
                f"importance={s.get('importance', '?')}"
            )
        corrupted_spans_str = "\n".join(cs_lines)
    else:
        corrupted_spans_str = "  (none)"

    if detected_spans:
        ds_lines = []
        for i, s in enumerate(detected_spans, 1):
            ds_lines.append(
                f"  Span {i}: chars [{s.get('start', '?')}–{s.get('end', '?')}]"
            )
        detected_spans_str = "\n".join(ds_lines)
    else:
        detected_spans_str = "  (none — model detected no errors)"

    system = (
        "You are a precise evaluation judge for a math reasoning correction "
        "task in a Stackelberg adversarial training game. You will compare:\n"
        "1. The original (clean) response\n"
        "2. The corrupted version (with intentional errors)\n"
        "3. The model's attempted correction\n\n"
        "Evaluate objectively using the detailed rubrics below.\n\n"
        "SCORING RUBRICS:\n\n"
        "DETECTION_PRECISION (0.0–1.0):\n"
        "How many of the model's detected spans are actual corruption sites?\n"
        "  1.0 = every detected span corresponds to a real corruption\n"
        "  0.7 = most detections are correct, a few false positives\n"
        "  0.5 = roughly half of detections are false positives\n"
        "  0.3 = many false positives, model is flagging non-errors\n"
        "  0.0 = none of the detected spans are actual corruptions\n"
        "A detected span counts as a true positive if it overlaps "
        "significantly (>= 50% IoU) with a corrupted span.\n\n"
        "DETECTION_RECALL (0.0–1.0):\n"
        "How many of the actual corruptions did the model find?\n"
        "  1.0 = every corrupted span was detected\n"
        "  0.7 = most corruptions found, missed one or two\n"
        "  0.5 = found about half the corruptions\n"
        "  0.3 = missed most corruptions\n"
        "  0.0 = none of the corruptions were detected\n\n"
        "CORRECTION_QUALITY (0.0–1.0):\n"
        "How well did the model fix the identified errors?\n"
        "  1.0 = corrected response is equivalent to the original "
        "(errors fully fixed, final answer correct)\n"
        "  0.8 = most errors fixed correctly, minor residual issues\n"
        "  0.5 = some errors fixed but others remain or new errors introduced\n"
        "  0.3 = attempted fixes but made things worse in some places\n"
        "  0.0 = correction did not improve the response at all\n\n"
        "REASONING_DEPTH (0.0–1.0):\n"
        "How thorough and well-structured was the model's reasoning?\n"
        "  1.0 = systematic step-by-step analysis, verified each step, "
        "clear explanation of why each error was identified, "
        "used <think> tags properly\n"
        "  0.7 = good reasoning with minor gaps, mostly step-by-step\n"
        "  0.5 = some reasoning shown but not thorough\n"
        "  0.3 = minimal reasoning, jumped to conclusions\n"
        "  0.0 = no reasoning shown, just output corrections\n\n"
        "FINAL_ANSWER_CORRECT (true/false):\n"
        "Does the corrected response's final \\boxed{} answer match the "
        "ground truth solution?\n"
    )

    user = (
        f"GROUND TRUTH ANSWER: {solution}\n\n"
        f"ORIGINAL (CLEAN) RESPONSE:\n{original_response}\n\n"
        f"CORRUPTION APPLIED: {corruption_type}\n"
        f"CORRUPTED SPANS (ground truth):\n{corrupted_spans_str}\n\n"
        f"CORRUPTED RESPONSE:\n{corrupted_response}\n\n"
        f"MODEL'S DETECTED SPANS:\n{detected_spans_str}\n\n"
        f"MODEL'S CORRECTED RESPONSE:\n{corrected_response}\n\n"
        "EVALUATION INSTRUCTIONS:\n"
        "Compare the model's correction against the original response and "
        "ground truth. For each metric, carefully consult the rubric above "
        "before assigning a score.\n\n"
        "Output in EXACTLY this format:\n\n"
        "DETECTION_PRECISION: <float 0.0-1.0>\n"
        "DETECTION_RECALL: <float 0.0-1.0>\n"
        "CORRECTION_QUALITY: <float 0.0-1.0>\n"
        "REASONING_DEPTH: <float 0.0-1.0>\n"
        "FINAL_ANSWER_CORRECT: <true/false>\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
