"""custom reward functions for GRPO math training.

each function follows the TRL reward_funcs signature:
    (prompts, completions, *, <dataset_columns>, **kwargs) -> list[float]

two rewards are combined additively by the GRPOTrainer:
    1. accuracy_reward – checks if the model's boxed answer matches ground truth
    2. format_reward   – encourages structured <think>...</think> + boxed
"""

import re
from src.utils import extract_boxed, normalise


def accuracy_reward(
    completions: list[list[dict[str, str]]],
    solution: list[str],
    **kwargs,
) -> list[float]:
    """award 1.0 if the boxed answer matches the ground-truth solution."""
    rewards = []
    for completion_msgs, gt in zip(completions, solution):
        # grab the text of the assistant's completion
        content = completion_msgs[-1]["content"] if completion_msgs else ""
        predicted = extract_boxed(content)
        if predicted is not None and normalise(predicted) == normalise(gt):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def format_reward(
    completions: list[list[dict[str, str]]],
    **kwargs,
) -> list[float]:
    """award 1.0 if the completion uses <think>...</think> AND boxed."""
    think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL)
    boxed_pattern = re.compile(r"\\boxed\{[^}]*\}")

    rewards = []
    for completion_msgs in completions:
        content = completion_msgs[-1]["content"] if completion_msgs else ""
        has_think = bool(think_pattern.search(content))
        has_boxed = bool(boxed_pattern.search(content))
        rewards.append(1.0 if (has_think and has_boxed) else 0.0)
    return rewards


# single-response scoring (used by median selection)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{[^}]*\}")


def score_response(text: str, solution: str) -> float:
    """score a single response text against its ground-truth solution.

    returns sum of accuracy and format rewards. range [0.0, 2.0].
    """
    acc = 0.0
    predicted = extract_boxed(text)
    if predicted is not None and normalise(predicted) == normalise(solution):
        acc = 1.0

    fmt = 0.0
    if _THINK_RE.search(text) and _BOXED_RE.search(text):
        fmt = 1.0

    return acc + fmt
