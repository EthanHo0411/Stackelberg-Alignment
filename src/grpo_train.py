"""GRPO training of Qwen2.5-0.5B-Instruct with QLoRA.

launch with:
    accelerate launch src/grpo_train.py

or single-GPU:
    python src/grpo_train.py
"""

import sys
import os

# make sure the project root is on the path so `src.*` imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOTrainer

from src.config import (
    MODEL_PATH,
    get_bnb_config,
    get_lora_config,
    get_grpo_config,
)
from src.data_utils import get_dataset
from src.reward_functions import accuracy_reward, format_reward


def main() -> None:
    # 1. load tokenizer
    print(f"Loading tokenizer from {MODEL_PATH} …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. load 4-bit quantized model
    print("Loading 4-bit quantized model …")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=get_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # need this off for gradient checkpointing to work

    # 3. prepare dataset
    print("Preparing competition_math dataset …")
    train_dataset = get_dataset()
    print(f"  ➜ {len(train_dataset)} training examples loaded.")

    # 4. instantiate GRPOTrainer
    print("Setting up GRPOTrainer with QLoRA …")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[accuracy_reward, format_reward],
        args=get_grpo_config(),
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=get_lora_config(),
    )

    # 5. train
    print("Starting GRPO training …")
    trainer.train()

    # 6. save adapter + tokenizer
    output_path = get_grpo_config().output_dir
    print(f"Saving QLoRA adapter to {output_path} …")
    trainer.save_model(output_path)
    tokenizer.save_pretrained(output_path)
    print("Done ✓")


if __name__ == "__main__":
    main()
