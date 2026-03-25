"""utility functions used across the Stackelberg GRPO pipeline."""

import re
import json
from typing import Optional


def extract_boxed(text: str) -> Optional[str]:
    matches = re.findall(r"\\boxed\{([^}]*)\}", text)
    return matches[-1].strip() if matches else None


def normalise(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def parse_spans_json(text: str) -> list[dict]:
    # try to extract a JSON array first
    array_match = re.search(r"\[.*?\]", text, re.DOTALL)
    if array_match:
        try:
            spans = json.loads(array_match.group())
            if isinstance(spans, list):
                return [
                    s for s in spans
                    if isinstance(s, dict) and "start" in s and "end" in s
                ]
        except json.JSONDecodeError:
            pass

    # fallback: find individual JSON objects
    spans = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(m.group())
            if "start" in obj and "end" in obj:
                obj.setdefault("importance", 1.0)
                spans.append(obj)
        except json.JSONDecodeError:
            continue
    return spans


def span_overlaps(span_a: dict, span_b: dict, threshold: float = 0.5) -> bool:
    start_a, end_a = span_a["start"], span_a["end"]
    start_b, end_b = span_b["start"], span_b["end"]
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)
    overlap = max(0, overlap_end - overlap_start)
    union = max(end_a, end_b) - min(start_a, start_b)
    if union == 0:
        return False
    return (overlap / union) >= threshold


def compute_span_f1(
    predicted: list[dict],
    ground_truth: list[dict],
    overlap_threshold: float = 0.5,
) -> tuple[float, float, float]:
    if not ground_truth and not predicted:
        return 1.0, 1.0, 1.0
    if not predicted:
        return 0.0, 0.0, 0.0
    if not ground_truth:
        return 0.0, 1.0, 0.0

    tp = 0
    matched_gt = set()
    for p in predicted:
        for i, g in enumerate(ground_truth):
            if i not in matched_gt and span_overlaps(p, g, overlap_threshold):
                tp += 1
                matched_gt.add(i)
                break

    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(ground_truth) if ground_truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1
