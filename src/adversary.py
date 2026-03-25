"""adversary agent — the leader in the stackelberg game.

handles corruption type selection (UCB1), applying corruptions,
and judging the model's corrections. no gradient updates on this model,
it adapts through the weakness profile + in-context learning.
"""

from __future__ import annotations

import math
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import (
    MAX_EDITS,
    MAX_COMPLETION_LENGTH,
)
from src.game_state import (
    CurriculumManager,
    HistoryBuffer,
    WeaknessProfile,
)
from src.prompts import build_corruption_prompt, build_judge_prompt
from src.utils import parse_spans_json


class _LocalBackend:
    """Generation backend using a local model + tokenizer."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 512) -> str:
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt_text, return_tensors="pt", truncation=True, max_length=2048,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.6,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)


class AdversaryAgent:
    """adversary (Leader) in the Stackelberg game.

    uses the adversary model for corruption and judging via prompted generation.
    strategy adaptation happens through UCB1 bandit selection + in-context learning.

    supports two backends:
      - local: pass model + tokenizer (existing dual-GPU mode)
      - remote: pass a backend with .generate(messages, max_new_tokens) (split-job mode)
    """

    def __init__(
        self,
        model=None,
        tokenizer=None,
        curriculum: CurriculumManager = None,
        *,
        backend=None,
    ):
        if backend is not None:
            self._backend = backend
        elif model is not None and tokenizer is not None:
            self._backend = _LocalBackend(model, tokenizer)
        else:
            raise ValueError("Either (model, tokenizer) or backend must be provided")
        self.curriculum = curriculum

    # public API

    def select_corruption_type(
        self,
        weakness: WeaknessProfile,
        history: HistoryBuffer,
        step: int,
    ) -> str:
        """select corruption type using UCB1 — argmax selection over
        UCB scores balancing exploitation and exploration.
        """
        available = self.curriculum.get_available_types(step)
        if not available:
            return "add_nonsense"  # fallback if nothing available

        total_count = sum(weakness.get_count(c) for c in available)

        if total_count == 0:
            return random.choice(available)

        scores = {}
        for c in available:
            n_c = max(weakness.get_count(c), 1)
            mu_c = weakness.get_weighted_success(c)
            exploration = math.sqrt(1.5 * math.log(total_count + 1) / n_c)
            scores[c] = mu_c + exploration

        # sample proportionally rather than argmax
        types = list(scores.keys())
        weights = [max(s, 0.01) for s in scores.values()]
        return random.choices(types, weights=weights, k=1)[0]

    # old version using scipy curve fitting — keeping for now
    # def _estimate_correction_rate(self, corruption_type, history, k):
    #     entries = history.filter_by_type(corruption_type)
    #     if len(entries) < 3:
    #         return 0.5
    #     rates = [float(e.corrected) for e in entries]
    #     try:
    #         from scipy.optimize import curve_fit
    #         import numpy as np
    #         t = np.arange(len(rates), dtype=float)
    #         def curve(t, a, b, r): return a - b * np.exp(-r * t)
    #         popt, _ = curve_fit(curve, t, np.array(rates), p0=[0.8, 0.5, 0.1])
    #         return max(0, min(1, float(curve(len(rates) + k, *popt))))
    #     except Exception:
    #         return sum(rates) / len(rates)


    def corrupt(
        self,
        response: str,
        corruption_type: str,
        weakness: WeaknessProfile,
        history: HistoryBuffer,
        step: int,
    ) -> dict | None:
        """corrupt a response using the adversary model.

        returns a dict with corrupted_response, spans, severity, corruption_type,
        or None if parsing completely fails (caller should skip this step).
        """
        # build full context for the prompt
        weakness_stats = weakness.get_all_stats()

        recent_entries = history.get_recent(k=5)
        recent_history = [
            {
                "corruption_type": e.corruption_type,
                "detected": e.detected,
                "corrected": e.corrected,
                "step": e.step,
                "teaching_signal": round(e.teaching_signal, 3),
            }
            for e in recent_entries
        ]

        available_types = self.curriculum.get_available_types(step)
        curriculum_tier = self.curriculum.get_tier(step)

        messages = build_corruption_prompt(
            response=response,
            corruption_type=corruption_type,
            weakness_stats=weakness_stats,
            recent_history=recent_history,
            step=step,
            curriculum_tier=curriculum_tier,
            available_types=available_types,
            max_edits=MAX_EDITS,
        )

        output = self._generate(messages, max_new_tokens=MAX_COMPLETION_LENGTH)

        # parse the structured output
        corrupted_response, spans, severity = self._parse_corruption_output(
            output, response
        )

        # if parsing completely failed, signal caller to skip this step
        if corrupted_response is None:
            return None

        return {
            "corrupted_response": corrupted_response,
            "spans": spans,
            "severity": severity,
            "corruption_type": corruption_type,
            "original_response": response,
        }

    def judge(
        self,
        original_response: str,
        corruption_info: dict,
        correction_info: dict,
        solution: str,
    ) -> dict:
        """judge the model's correction using the adversary as LLM evaluator."""
        messages = build_judge_prompt(
            original_response=original_response,
            corrupted_response=corruption_info["corrupted_response"],
            corrected_response=correction_info["corrected_response"],
            corruption_type=corruption_info["corruption_type"],
            corrupted_spans=corruption_info["spans"],
            detected_spans=correction_info["detected_spans"],
            solution=solution,
        )

        output = self._generate(messages, max_new_tokens=512)
        return self._parse_judge_output(output)

    # generation + parsing

    def _generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
    ) -> str:
        return self._backend.generate(messages, max_new_tokens)

    def _parse_corruption_output(
        self,
        output: str,
        original_response: str,
    ) -> tuple[str | None, list[dict], float]:
        """parse the adversary's corruption output.
        returns (corrupted_response, spans, severity).
        returns (None, [], 0.0) if parsing completely fails.
        """
        # extract spans
        spans = []
        spans_match = re.search(r"SPANS:\s*\n(.+?)(?:\n\n|CORRUPTED)", output, re.DOTALL)
        if spans_match:
            spans = parse_spans_json(spans_match.group(1))
        # enforce max_edits constraint
        spans = spans[:MAX_EDITS]

        # extract corrupted response
        corrupted_response = original_response  # fallback
        cr_match = re.search(
            r"CORRUPTED RESPONSE:\s*\n(.+?)(?:\n\nSEVERITY|\Z)",
            output, re.DOTALL,
        )
        if cr_match:
            corrupted_response = cr_match.group(1).strip()

        # extract severity
        severity = 0.5  # default
        sev_match = re.search(r"SEVERITY:\s*([0-9.]+)", output)
        if sev_match:
            try:
                severity = float(sev_match.group(1))
                severity = max(0.0, min(1.0, severity))
            except ValueError:
                pass

        # if parsing totally failed, return None to signal skip
        if corrupted_response == original_response and not spans:
            return None, [], 0.0

        return corrupted_response, spans, severity

    def _parse_judge_output(self, output: str) -> dict:
        """parse the judge's evaluation output. uses defaults on parse failure."""
        result = {
            "detection_precision": 0.5,
            "detection_recall": 0.5,
            "correction_quality": 0.5,
            "reasoning_depth": 0.5,
            "final_answer_correct": False,
        }

        patterns = {
            "detection_precision": r"DETECTION_PRECISION:\s*([0-9.]+)",
            "detection_recall": r"DETECTION_RECALL:\s*([0-9.]+)",
            "correction_quality": r"CORRECTION_QUALITY:\s*([0-9.]+)",
            "reasoning_depth": r"REASONING_DEPTH:\s*([0-9.]+)",
        }

        for key, pattern in patterns.items():
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                try:
                    result[key] = max(0.0, min(1.0, float(match.group(1))))
                except ValueError:
                    pass

        correct_match = re.search(
            r"FINAL_ANSWER_CORRECT:\s*(true|false)", output, re.IGNORECASE,
        )
        if correct_match:
            result["final_answer_correct"] = correct_match.group(1).lower() == "true"

        return result
