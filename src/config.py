"""configuration for Stackelberg GRPO training. two models, lazy ML constructors."""

import os

# define the paths for the models, datasets and teh final output
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Qwen2.5-0.5B-Instruct")
ADVERSARY_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
DATASET_PATH = os.path.join(PROJECT_ROOT, "datasets", "qwedsacf", "competition_math")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "grpo-qwen2.5-0.5b-qlora")

# simple system prompt
SYSTEM_PROMPT = (
    "You are a helpful math assistant. "
    "Solve the problem step by step inside <think>...</think> tags, "
    "then give your final answer inside \\boxed{}."
)



# stackelberg game hyperparams

# adversary utility weights
LAMBDA_ADV = 0.5          # adversarial-cooperative disposition
MU_TEACH = 0.4            # teaching weight within cooperative term

# loss weights
LAMBDA_STD = 0.5          # standard GRPO loss weight
LAMBDA_ROBUST = 0.5       # robust (correction) loss weight

# action constraints
MAX_EDITS = 3             # max corrupted spans per response

# group size for advantage normalization
NUM_GENERATIONS = 4

# game state params
HISTORY_BUFFER_SIZE = 50  # number of recent steps to keep in H(t)
EQUILIBRIUM_WINDOW = 100  # window size for equilibrium detection

# curriculum thresholds (difficulty goes up with training steps)
T1 = 100                  # unlock delete_parts, swap_adjacent_steps
T2 = 300                  # unlock modify_numbers, insert_false_facts
T3 = 600                  # unlock swap_logic, introduce_contradiction

# Stackelberg training params
STACKELBERG_LR = 5e-6
STACKELBERG_MAX_STEPS = 1500
STACKELBERG_BATCH_SIZE = 1         # per-device
STACKELBERG_GRAD_ACCUM = 4         # effective batch
MAX_COMPLETION_LENGTH = 512
MAX_PROMPT_LENGTH = 256
MAX_CORRECTION_LENGTH = 600        # correction might be longer than original, to be tuned
SAVE_STEPS = 100
LOG_STEPS = 10
SEED = 42



# lazy loading constructor — avoids hardware validation issues when importing
# only actually builds the config objects when they're first used


_bnb_config = None
_lora_config = None
_grpo_config = None


def get_bnb_config():
    """4-bit quantization config (NF4)."""
    global _bnb_config
    if _bnb_config is None:
        import torch
        from transformers import BitsAndBytesConfig
        _bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return _bnb_config



def get_lora_config():
    """QLoRA adapter config."""
    global _lora_config
    if _lora_config is None:
        from peft import LoraConfig, TaskType
        _lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
    return _lora_config




def get_grpo_config():
    """GRPOConfig for the original trl trainer (used by grpo_train.py)."""
    global _grpo_config
    if _grpo_config is None:
        from trl import GRPOConfig
        kwargs = dict(
            output_dir=OUTPUT_DIR,
            learning_rate=5e-6,
            num_train_epochs=1,
            bf16=True,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_generations=4,
            max_completion_length=512,
            max_prompt_length=256,
            logging_steps=10,
            save_steps=100,
            save_total_limit=3,
            gradient_checkpointing=True,
            report_to="none",
            seed=42,
        )
        try:
            _grpo_config = GRPOConfig(**kwargs)
        except TypeError:
            kwargs.pop("max_prompt_length", None)
            _grpo_config = GRPOConfig(**kwargs)
    return _grpo_config


# for backward compatibility
class _LazyConfigProxy:
    @property
    def bnb_config(self):
        return get_bnb_config()

    @property
    def lora_config(self):
        return get_lora_config()

    @property
    def grpo_config(self):
        return get_grpo_config()

_proxy = _LazyConfigProxy()
