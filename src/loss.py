"""loss functions for the stackelberg GRPO pipeline.

two loss terms:
  - GRPO loss: advantage-weighted log-prob
  - robust loss: correction quality weighted by advantage
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import (
    LAMBDA_STD,
    LAMBDA_ROBUST,
)


def compute_log_probs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prefix: str,
    target: str,
) -> torch.Tensor:
    """compute log-probabilities of target tokens conditioned on prefix.

    returns the mean log-probability across target tokens (scalar tensor).
    """
    full_text = prefix + target
    full_enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=2048)
    input_ids = full_enc["input_ids"].to(model.device)
    attention_mask = full_enc["attention_mask"].to(model.device)
    seq_len = input_ids.shape[1]

    # figure out where the target tokens start
    if prefix:
        prefix_enc = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=2048)
        prefix_len = prefix_enc["input_ids"].shape[1]
    else:
        prefix_len = 1  # use first token as context, predict from second

    if seq_len <= prefix_len:
        return torch.tensor(0.0, device=model.device, requires_grad=True)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # (1, seq_len, vocab_size)

    # shift: logits at position i predict token at position i
    shift_logits = logits[:, prefix_len - 1:-1, :]
    shift_labels = input_ids[:, prefix_len:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    return token_log_probs.mean()


def compute_grpo_loss(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    responses: list[str],
    advantages: list[float],
) -> torch.Tensor:
    """standard GRPO loss: -1/N * sum(A_i * log pi(r_i | prompt))"""
    if not responses:
        return torch.tensor(0.0, device=model.device, requires_grad=True)

    loss = torch.tensor(0.0, device=model.device, requires_grad=True)
    for response, advantage in zip(responses, advantages):
        if abs(advantage) < 1e-8:
            continue
        log_prob = compute_log_probs(model, tokenizer, prompt_text, response)
        loss = loss + advantage * log_prob

    return -loss.clone() / max(len(responses), 1)


def compute_robust_loss(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    corrupted_prefix: str,
    corrected_response: str,
    correction_advantage: float,
) -> torch.Tensor:
    """robust correction loss — weights correction quality by advantage."""
    if abs(correction_advantage) < 1e-8:
        return torch.tensor(0.0, device=model.device, requires_grad=True)

    log_prob = compute_log_probs(model, tokenizer, corrupted_prefix, corrected_response)
    return -correction_advantage * log_prob


def compute_total_loss(
    grpo_loss: torch.Tensor,
    robust_loss: torch.Tensor,
) -> torch.Tensor:
    """weighted sum of both losses."""
    return LAMBDA_STD * grpo_loss + LAMBDA_ROBUST * robust_loss


# TODO: might need KL regularization later — keeping for reference
# def compute_kl_loss(model, tokenizer, corrected_text, corrupted_text):
#     """approx KL between corrected and corrupted sequences."""
#     log_p_corrected = compute_sequence_log_prob(model, tokenizer, corrected_text)
#     log_p_corrupted = compute_sequence_log_prob(model, tokenizer, corrupted_text)
#     kl = (log_p_corrected - log_p_corrupted).abs()
#     return kl
