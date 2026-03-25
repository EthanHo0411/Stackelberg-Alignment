"""dataset loading and formatting for GRPO math training."""

from datasets import load_from_disk
from src.config import DATASET_PATH, SYSTEM_PROMPT
from src.utils import extract_boxed


def _format_prompt(example: dict) -> dict:
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["problem"]},
    ]

    # grab a clean ground-truth answer for the reward function
    ground_truth = extract_boxed(example["solution"])
    if ground_truth is None:
        # fallback: just use the full solution string
        ground_truth = example["solution"].strip()

    return {"prompt": prompt, "solution": ground_truth}


def get_dataset(path: str = DATASET_PATH):
    ds = load_from_disk(path)

    if hasattr(ds, "keys"):
        ds = ds["train"]

    ds = ds.map(_format_prompt, remove_columns=ds.column_names)
    return ds
