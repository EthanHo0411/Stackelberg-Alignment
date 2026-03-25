"""Stackelberg Game GRPO Trainer — main training loop.

the 8 phases per step:
  1. generate a bunch of responses, pick the middle one
  2. adversary corrupts it (the sneaky part)
  3. policy model tries to detect + fix the corruption
  4. adversary judges how well the fix went
  5. compute advantages (how much better/worse did we do)
  6. compute losses (GRPO + robust)
  7. backprop and update weights
  8. update game state, check if we've converged
"""

import os
import sys
import random
import json
from datetime import datetime

import torch
from torch.utils.data import DataLoader

# make sure we can import from src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    OUTPUT_DIR,
    STACKELBERG_LR,
    STACKELBERG_MAX_STEPS,
    STACKELBERG_BATCH_SIZE,
    STACKELBERG_GRAD_ACCUM,
    NUM_GENERATIONS,
    LAMBDA_ADV,
    MU_TEACH,
    MAX_EDITS,
    SAVE_STEPS,
    LOG_STEPS,
    SEED,
)
from src.models import load_policy_model, load_adversary_model
from src.data_utils import get_dataset
from src.game_state import (
    WeaknessProfile,
    HistoryBuffer,
    HistoryEntry,
    CurriculumManager,
)
from src.generation import generate_responses, select_median_response
from src.adversary import AdversaryAgent
from src.correction import generate_correction
from src.advantage import compute_advantage, compute_adversary_utility
from src.loss import (
    compute_grpo_loss,
    compute_robust_loss,
    compute_total_loss,
)
from src.equilibrium import EquilibriumDetector
from src.reward_functions import score_response
from src.prompts import build_correction_prompt


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    set_seed(SEED)

    # load both models: policy is the one we train, adversary just does inference
    print("=" * 60)
    print("Stackelberg Game GRPO Training")
    print("=" * 60)

    policy_model, policy_tokenizer = load_policy_model()
    adversary_model, adversary_tokenizer = load_adversary_model()

    # grab the math dataset
    print("\n[data] Loading competition_math dataset")
    dataset = get_dataset()
    print(f"[data] {len(dataset)} training examples loaded")

    dataloader = DataLoader(
        dataset,
        batch_size=STACKELBERG_BATCH_SIZE,
        shuffle=True,
    )

    # set up all the game state stuff — weakness tracking, history, curriculum, etc.
    weakness_profile = WeaknessProfile()
    history_buffer = HistoryBuffer()
    curriculum = CurriculumManager()
    equilibrium_detector = EquilibriumDetector()

    adversary = AdversaryAgent(
        model=adversary_model,
        tokenizer=adversary_tokenizer,
        curriculum=curriculum,
    )

    # only train the LoRA adapters on the policy model, adversary stays frozen
    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=STACKELBERG_LR)

    # main training loop — we accumulate gradients over multiple steps
    # before doing an actual optimizer update
    global_step = 0
    accum_loss = 0.0
    reward_history: list[float] = []
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log_path = os.path.join(OUTPUT_DIR, "training_log.jsonl")
    log_file = open(log_path, "a")

    print(f"\n[train] Starting training for up to {STACKELBERG_MAX_STEPS} steps")
    print(f"[train] Batch size: {STACKELBERG_BATCH_SIZE}, "
          f"Grad accum: {STACKELBERG_GRAD_ACCUM}, "
          f"Effective batch: {STACKELBERG_BATCH_SIZE * STACKELBERG_GRAD_ACCUM}")
    print(f"[train] Logging every {LOG_STEPS} steps, saving every {SAVE_STEPS} steps")
    print()

    policy_model.train()

    for epoch in range(100):  # just a big number, we break out via max_steps
        for batch in dataloader:
            if global_step >= STACKELBERG_MAX_STEPS:
                break

            # dataloader gives us the prompt messages and ground truth solution
            prompts = batch["prompt"]
            solutions = batch["solution"]

            # go through each example one by one (batch_size=1 usually)
            for idx in range(len(solutions)):
                prompt_msgs = prompts[idx] if isinstance(prompts[idx], list) else json.loads(prompts[idx])
                solution = solutions[idx]

                try:
                    step_metrics = _run_one_step(
                        policy_model=policy_model,
                        policy_tokenizer=policy_tokenizer,
                        adversary=adversary,
                        prompt_msgs=prompt_msgs,
                        solution=solution,
                        weakness_profile=weakness_profile,
                        history_buffer=history_buffer,
                        curriculum=curriculum,
                        step=global_step,
                        optimizer=optimizer,
                        grad_accum_steps=STACKELBERG_GRAD_ACCUM,
                        reward_history=reward_history,
                    )
                except Exception as e:
                    print(f"[step {global_step}] Error: {e}")
                    global_step += 1
                    continue

                if step_metrics is None:
                    # corruption parse failed — step skipped
                    global_step += 1
                    continue

                accum_loss += step_metrics.get("total_loss", 0.0)

                # feed metrics into the equilibrium detector so it can
                # figure out if training has converged
                equilibrium_detector.record({
                    "adversary_reward": step_metrics.get("adversary_utility", 0),
                    "model_accuracy": 1.0 if step_metrics.get("final_answer_correct", False) else 0.0,
                    "detection_f1": step_metrics.get("f1", 0),
                    "corruption_type": step_metrics.get("corruption_type", ""),
                })

                # print a summary every N steps so we know what's happening
                if (global_step + 1) % LOG_STEPS == 0:
                    avg_loss = accum_loss / LOG_STEPS
                    print(
                        f"[step {global_step + 1}] "
                        f"loss={avg_loss:.4f} "
                        f"type={step_metrics.get('corruption_type', '?')} "
                        f"detected={step_metrics.get('correctly_detected', '?')} "
                        f"A_total={step_metrics.get('advantage_total', 0):.3f} "
                        f"R_corr={step_metrics.get('r_corrected', 0):.2f}"
                    )
                    accum_loss = 0.0

                # dump the full metrics to jsonl for later analysis
                log_entry = {
                    "step": global_step,
                    "timestamp": datetime.now().isoformat(),
                    **{k: (v if not isinstance(v, torch.Tensor) else v.item())
                       for k, v in step_metrics.items()},
                }
                log_file.write(json.dumps(log_entry, default=str) + "\n")
                log_file.flush()

                # save a checkpoint periodically in case something crashes
                if (global_step + 1) % SAVE_STEPS == 0:
                    ckpt_path = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step + 1}")
                    print(f"[save] Saving checkpoint to {ckpt_path}")
                    policy_model.save_pretrained(ckpt_path)
                    policy_tokenizer.save_pretrained(ckpt_path)

                # check if we've hit equilibrium — if it's good we stop,
                # if it's bad we make the corruptions harder
                reached, is_good = equilibrium_detector.check()
                if reached:
                    if is_good:
                        print(f"\n[equilibrium] Good equilibrium reached at step {global_step + 1}!")
                        global_step = STACKELBERG_MAX_STEPS  # break out
                        break
                    else:
                        print(f"[equilibrium] Bad equilibrium at step {global_step + 1} — advancing curriculum")
                        curriculum.advance()
                        equilibrium_detector.reset()

                global_step += 1

        if global_step >= STACKELBERG_MAX_STEPS:
            break

    # save the final trained model
    log_file.close()
    final_path = os.path.join(OUTPUT_DIR, "final")
    print(f"\n[save] Saving final model to {final_path}")
    policy_model.save_pretrained(final_path)
    policy_tokenizer.save_pretrained(final_path)
    print("Done.")


def _run_one_step(
    policy_model,
    policy_tokenizer,
    adversary: AdversaryAgent,
    prompt_msgs: list[dict],
    solution: str,
    weakness_profile: WeaknessProfile,
    history_buffer: HistoryBuffer,
    curriculum: CurriculumManager,
    step: int,
    optimizer: torch.optim.Optimizer,
    grad_accum_steps: int,
    reward_history: list[float] | None = None,
) -> dict | None:
    """run one full iteration of the stackelberg game for a single math problem.

    returns a dict of metrics for logging, or None if the step was skipped
    (e.g., corruption parse failure).
    """
    # pull out the actual math problem text from the chat messages
    problem_statement = ""
    for msg in prompt_msgs:
        if msg.get("role") == "user":
            problem_statement = msg.get("content", "")
            break

    # phase 1: GENERATION
    # have the policy model generate G different answers, then pick the
    # median one (not best, not worst — middle of the pack)
    all_responses = generate_responses(
        policy_model, policy_tokenizer, prompt_msgs, NUM_GENERATIONS,
    )
    median_response, all_scores = select_median_response(all_responses, solution)

    # phase 2: CORRUPTION (adversary's turn)
    # the adversary picks a corruption type using UCB1,
    # then actually corrupts the median response
    corruption_type = adversary.select_corruption_type(
        weakness_profile, history_buffer, step,
    )
    corruption_info = adversary.corrupt(
        response=median_response,
        corruption_type=corruption_type,
        weakness=weakness_profile,
        history=history_buffer,
        step=step,
    )

    # if corruption parse completely failed, skip this step
    if corruption_info is None:
        return None

    # phase 3: CORRECTION (policy model's turn)
    # the policy model gets the corrupted response and has to figure out
    # what's wrong with it. it doesn't know what type of corruption was used
    # or what the original response looked like — just the broken version
    available_types = curriculum.get_available_types(step)
    correction_info = generate_correction(
        model=policy_model,
        tokenizer=policy_tokenizer,
        corrupted_response=corruption_info["corrupted_response"],
        available_types=available_types,
        problem_statement=problem_statement,
    )

    # phase 4: EVALUATION (adversary judges the correction)
    # the adversary now acts as an LLM judge — it can see everything
    # (original, corrupted, corrected, ground truth) and scores the
    # policy model on detection precision/recall, correction quality, etc.
    judge_result = adversary.judge(
        original_response=median_response,
        corruption_info=corruption_info,
        correction_info=correction_info,
        solution=solution,
    )

    # phase 5: ADVANTAGE
    # compute the 3-component advantage: did the correction actually
    # help? did the model detect the right spans?
    adv_components = compute_advantage(
        corrected_response=correction_info["corrected_response"],
        original_responses=all_responses,
        solution=solution,
        corrupted_spans=corruption_info["spans"],
        detected_spans=correction_info["detected_spans"],
        made_corrections=correction_info["made_corrections"],
        corruption_type=corruption_type,
        severity=corruption_info["severity"],
        curriculum=curriculum,
    )

    # normalize scores across the group for GRPO
    mean_score = sum(all_scores) / len(all_scores) if all_scores else 0
    std_score = max(
        (sum((s - mean_score) ** 2 for s in all_scores) / len(all_scores)) ** 0.5,
        1e-8,
    )
    grpo_advantages = [(s - mean_score) / std_score for s in all_scores]

    # compute the adversary's utility
    corrected_well = adv_components["r_corrected"] > adv_components["r_mean"]
    reasoning_depth = judge_result.get("reasoning_depth", 0.5)
    adv_utility = compute_adversary_utility(
        correctly_detected=adv_components["correctly_detected"],
        corrected_well=corrected_well,
        r_corrected=adv_components["r_corrected"],
        f1=adv_components["f1"],
        reasoning_depth=reasoning_depth,
        lambda_adv=LAMBDA_ADV,
        mu_teach=MU_TEACH,
    )

    # save the adversary reward so the strategy can use it later
    if reward_history is not None:
        reward_history.append(adv_utility)

    # phase 6: LOSS
    # three loss components:
    #   - GRPO loss: reward-weighted log probs across all G responses
    #   - robust loss: how well the correction did (weighted by advantage)
    prompt_text = policy_tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True,
    )

    # build the same correction prompt that was used during generation
    # so the loss is computed on the right conditioning
    correction_msgs = build_correction_prompt(
        corrupted_response=corruption_info["corrupted_response"],
        available_types=available_types,
        max_edits=MAX_EDITS,
        problem_statement=problem_statement,
    )
    correction_prefix = policy_tokenizer.apply_chat_template(
        correction_msgs, tokenize=False, add_generation_prompt=True,
    )

    # actually compute the losses with gradients enabled
    policy_model.train()

    grpo_loss = compute_grpo_loss(
        policy_model, policy_tokenizer,
        prompt_text, all_responses, grpo_advantages,
    )

    robust_loss = compute_robust_loss(
        policy_model, policy_tokenizer,
        correction_prefix,
        correction_info["corrected_response"],
        adv_components["total"],
    )

    # kl_loss = compute_kl_loss(
    #     policy_model, policy_tokenizer,
    #     correction_info["corrected_response"],
    #     corruption_info["corrupted_response"],
    # )

    total_loss = compute_total_loss(grpo_loss, robust_loss)

    # phase 7: UPDATE
    # scale loss for gradient accumulation and backprop
    scaled_loss = total_loss / grad_accum_steps
    scaled_loss.backward()

    # only actually step the optimizer every grad_accum_steps iterations
    # this gives us a larger effective batch size without needing more VRAM
    if (step + 1) % grad_accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy_model.parameters() if p.requires_grad],
            max_norm=2.0,
        )
        optimizer.step()
        optimizer.zero_grad()

    # phase 8: STATE UPDATE
    # tell the weakness profile whether the adversary "won" this round
    adv_success = not adv_components["correctly_detected"] or not corrected_well
    weakness_profile.update(
        corruption_type=corruption_type,
        success=adv_success,
        reward=adv_utility,
        severity=corruption_info["severity"],
        step=step,
    )

    teaching_signal = 0.5 * adv_components["f1"] + 0.5 * reasoning_depth
    history_buffer.append(HistoryEntry(
        corruption_type=corruption_type,
        detected=adv_components["correctly_detected"],
        corrected=corrected_well,
        step=step,
        teaching_signal=teaching_signal,
    ))

    # pack up all the metrics and send them back for logging
    return {
        "total_loss": total_loss.item(),
        "grpo_loss": grpo_loss.item(),
        "robust_loss": robust_loss.item(),
        "corruption_type": corruption_type,
        "severity": corruption_info["severity"],
        "correctly_detected": adv_components["correctly_detected"],
        "corrected_well": corrected_well,
        "advantage_total": adv_components["total"],
        "r_corrected": adv_components["r_corrected"],
        "r_mean": adv_components["r_mean"],
        "f1": adv_components["f1"],
        "precision": adv_components["precision"],
        "recall": adv_components["recall"],
        "adversary_utility": adv_utility,
        "teaching_signal": teaching_signal,
        "final_answer_correct": judge_result.get("final_answer_correct", False),
    }


if __name__ == "__main__":
    main()
