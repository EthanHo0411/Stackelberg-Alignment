"""advantage computation for the stackelberg game

computes 3-component advantage:
  A_total = A_base + A_detection + A_correction
"""

from src.game_state import CurriculumManager
from src.reward_functions import score_response
from src.utils import compute_span_f1

LAMBDA_DETECTION = 1.5  # detection quality weight


def compute_advantage(
    corrected_response: str,
    original_responses: list[str],
    solution: str,
    corrupted_spans: list[dict],
    detected_spans: list[dict],
    made_corrections: bool,
    corruption_type: str,
    severity: float,
    curriculum: CurriculumManager,
) -> dict:
    """compute the 3-component advantage for a single example.

    returns dict with keys: total, base, detection, correction,
    r_corrected, r_mean, precision, recall, f1, correctly_detected.
    """
    # score all original responses
    original_scores = [score_response(r, solution) for r in original_responses]
    r_mean = sum(original_scores) / len(original_scores) if original_scores else 0.0

    # score the corrected response
    r_corrected = score_response(corrected_response, solution)

    # base GRPO signal
    a_base = r_corrected - r_mean


    # detection quality — continuous F1-based signal
    # range: [-0.5, +0.5] centered at F1=0.5
    precision, recall, f1 = compute_span_f1(detected_spans, corrupted_spans)
    correctly_detected = (precision > 0.7) and (recall > 0.8)
    a_detection = LAMBDA_DETECTION * (f1 - 0.5)

    # difficulty-scaled correction bonus
    a_correction = 0.0
    if made_corrections:
        quality_signal = min(r_corrected / 2.0, 1.0)  # normalized to [0, 1]
        difficulty = curriculum.get_difficulty_level(corruption_type)
        difficulty_multiplier = 0.3 * difficulty  # scale by difficulty tier
        a_correction = quality_signal * difficulty_multiplier * severity

    total = a_base + a_detection + a_correction

    return {
        "total": total,
        "base": a_base,
        "detection": a_detection,
        "correction": a_correction,
        "r_corrected": r_corrected,
        "r_mean": r_mean,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correctly_detected": correctly_detected,
    }


def compute_adversary_utility(
    correctly_detected: bool,
    corrected_well: bool,
    r_corrected: float,
    f1: float,
    reasoning_depth: float,
    lambda_adv: float = 0.5,
    mu_teach: float = 0.4,
) -> float:
    """compute the adversary's utility — how much the adversary benefits this round."""

    # adversary "wins" if detection or correction failed
    u_adv = 1.0 if (not correctly_detected or not corrected_well) else 0.0

    # cooperative — penalize if correction score drops too low
    u_coop = -max(0.0, 0.8 - r_corrected)

    # teaching signal
    u_teach = 0.5 * f1 + 0.5 * reasoning_depth

    utility = lambda_adv * u_adv + (1 - lambda_adv) * (u_coop + mu_teach * u_teach)
    return utility
