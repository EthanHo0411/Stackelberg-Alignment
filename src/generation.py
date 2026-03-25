"""response generation and median selection for the Stackelberg GRPO pipeline."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import MAX_COMPLETION_LENGTH, NUM_GENERATIONS
from src.reward_functions import score_response


def generate_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_messages: list[dict[str, str]],
    num_generations: int = NUM_GENERATIONS,
    max_new_tokens: int = MAX_COMPLETION_LENGTH,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> list[str]:
    """generate num_generations responses for a single prompt. returns list of strings."""
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True,
                       max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    responses = []
    for _ in range(num_generations):
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        # decode only the newly generated tokens
        # print(f"DEBUG: generated {output_ids.shape[1]} tokens")
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        responses.append(text)

    return responses


def select_median_response(
    responses: list[str],
    solution: str,
) -> tuple[str, list[float]]:
    """select the median-reward response. scoring range [0, 2]."""
    scores = [score_response(r, solution) for r in responses]

    # sort by score, pick the middle index
    indexed = sorted(enumerate(scores), key=lambda x: x[1])
    median_idx = indexed[len(indexed) // 2][0]

    return responses[median_idx], scores
