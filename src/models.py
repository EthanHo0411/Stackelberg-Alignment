"""model loading for the Stackelberg GRPO pipeline."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model

from src.config import (
    MODEL_PATH,
    ADVERSARY_MODEL_PATH,
    get_bnb_config,
    get_lora_config,
)


def load_policy_model(
    model_path: str = MODEL_PATH,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """load the policy model with QLoRA adapters. returns (model, tokenizer)."""
    print(f"[models] Loading policy tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[models] Loading policy model (4-bit quantized + QLoRA)")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=get_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # need this off for gradient checkpointing to work
    model = get_peft_model(model, get_lora_config())
    model.print_trainable_parameters()

    return model, tokenizer



def load_adversary_model(
    model_path: str = ADVERSARY_MODEL_PATH,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """load the adversary model for inference only. loaded in 4-bit to save VRAM."""
    print(f"[models] Loading adversary tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[models] Loading adversary model (4-bit quantized, inference-only)")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=get_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False  #  freeze everything, no gradients needed

    return model, tokenizer
