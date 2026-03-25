"""model correction phase for the Stackelberg GRPO pipeline.

the policy model observes a corrupted response and tries to detect errors
and produce a corrected version. it does NOT see the original response,
the corruption type applied, or the ground-truth solution.
"""

from __future__ import annotations

import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import MAX_EDITS, MAX_CORRECTION_LENGTH
from src.prompts import build_correction_prompt
from src.utils import parse_spans_json


def generate_correction(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    corrupted_response: str,
    available_types: list[str],
    max_edits: int = MAX_EDITS,
    max_new_tokens: int = MAX_CORRECTION_LENGTH,
    problem_statement: str = "",
) -> dict:
    """generate a correction for a corrupted response.

    returns dict with corrected_response, detected_spans, made_corrections.
    """
    messages = build_correction_prompt(
        corrupted_response=corrupted_response,
        available_types=available_types,
        max_edits=max_edits,
        problem_statement=problem_statement,
    )

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt_text, return_tensors="pt", truncation=True, max_length=2048,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,  # lower temp for more careful correction
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return parse_correction_output(output_text, corrupted_response)


def parse_correction_output(output: str, fallback_response: str) -> dict:
    """parse the model's correction output into structured data.

    expected format:
        DETECTED SPANS:
        [{"start": ..., "end": ...}, ...]

        CORRECTED RESPONSE:
        <text or "NO CORRECTIONS NEEDED">
    """
    # extract detected spans
    # TODO: maybe refactor this later
    detected_spans = []
    spans_match = re.search(
        r"DETECTED SPANS:\s*\n(.+?)(?:\n\n|CORRECTED)",
        output, re.DOTALL,
    )
    if spans_match:
        detected_spans = parse_spans_json(spans_match.group(1))

    # extract corrected response
    corrected_response = fallback_response
    made_corrections = False

    cr_match = re.search(
        r"CORRECTED RESPONSE:\s*\n(.+)",
        output, re.DOTALL,
    )
    if cr_match:
        text = cr_match.group(1).strip()
        if "NO CORRECTIONS NEEDED" in text.upper():
            corrected_response = fallback_response
            made_corrections = False
        else:
            corrected_response = text
            made_corrections = True
    elif detected_spans:
        # has detections but no explicit corrected section — use full output as correction
        corrected_response = output.strip()
        made_corrections = True

    return {
        "corrected_response": corrected_response,
        "detected_spans": detected_spans,
        "made_corrections": made_corrections,
    }
