#!/usr/bin/env python3
"""Stackelberg GRPO Training Entry Point — dual-GPU production runner.

runs on a dual-GPU setup (e.g., two H200 1G slices):
policy model on GPU 0, adversary model on GPU 1.

Usage:
    python train.py                          # full training run
    python train.py --dry-run                # pre-flight checks only
    python train.py --resume                 # resume from latest checkpoint
    python train.py --max-steps 500          # override max training steps
    python train.py --policy-gpu 0 --adversary-gpu 1

all training logic is imported from src/; this file handles orchestration,
device placement, error handling, checkpointing, and progress reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import signal
import sys
import time
import traceback
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

# make sure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# argument parsing

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stackelberg GRPO Training — dual-GPU production runner.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python train.py --dry-run\n"
            "  python train.py --resume --max-steps 1000\n"
            "  python train.py --policy-gpu 0 --adversary-gpu 1 --log-dir ./runs/exp1\n"
        ),
    )
    parser.add_argument(
        "--resume", action="store_true", default=False,
        help="Resume training from the latest checkpoint in --log-dir.",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Override STACKELBERG_MAX_STEPS from config.py.",
    )
    parser.add_argument(
        "--policy-gpu", type=int, default=0,
        help="CUDA device ID for the policy model (default: 0).",
    )
    parser.add_argument(
        "--adversary-gpu", type=int, default=1,
        help="CUDA device ID for the adversary model (default: 1).",
    )
    parser.add_argument(
        "--log-dir", type=str, default=None,
        help="Output directory for checkpoints and logs. Defaults to config.OUTPUT_DIR.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Run pre-flight checks only (no training).",
    )
    parser.add_argument(
        "--wandb", choices=["online", "offline", "disabled"],
        default="disabled", dest="wandb_mode",
        help="wandb logging mode: online, offline, or disabled (default).",
    )
    parser.add_argument(
        "--adversary-socket", type=str, default=None,
        help="Path to adversary Unix socket (split-job mode). Mutually exclusive with local adversary.",
    )
    parser.add_argument(
        "--policy-model", type=str, default=None,
        help="Path to policy model directory. Defaults to config.MODEL_PATH.",
    )
    parser.add_argument(
        "--adversary-model", type=str, default=None,
        help="Path to adversary model directory. Defaults to config.ADVERSARY_MODEL_PATH.",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Path to dataset directory. Defaults to config.DATASET_PATH.",
    )
    return parser


# logging setup

def setup_logging(log_dir: str) -> logging.Logger:
    """configure a logger that writes to both console and an error log file."""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("stackelberg_train")
    logger.setLevel(logging.DEBUG)

    # console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(ch)

    # error file handler — WARNING and above
    error_log_path = os.path.join(log_dir, "errors.log")
    fh = logging.FileHandler(error_log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.WARNING)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(fh)

    return logger


## GPU memory utilities

def get_gpu_memory_mb(device_id: int) -> dict[str, float]:
    """return allocated and reserved GPU memory in MB for a CUDA device."""
    import torch
    if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0, "free_mb": 0.0}
    allocated = torch.cuda.memory_allocated(device_id) / (1024 ** 2)
    reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 2)
    total = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 2)
    free = total - reserved
    return {
        "allocated_mb": round(allocated, 1),
        "reserved_mb": round(reserved, 1),
        "total_mb": round(total, 1),
        "free_mb": round(free, 1),
    }


def format_gpu_status(policy_gpu: int, adversary_gpu: int) -> str:
    """format a one-line GPU memory status string."""
    p = get_gpu_memory_mb(policy_gpu)
    a = get_gpu_memory_mb(adversary_gpu)
    return (
        f"GPU{policy_gpu}(policy): {p['allocated_mb']:.0f}/{p['total_mb']:.0f}MB | "
        f"GPU{adversary_gpu}(adv): {a['allocated_mb']:.0f}/{a['total_mb']:.0f}MB"
    )


# phase timer

@contextmanager
def phase_timer(phase_name: str, step: int, logger: logging.Logger,
                policy_gpu: int = 0, adversary_gpu: int = 1):
    """context manager that times a training phase and logs status."""
    start = time.perf_counter()
    logger.info(f"  [step {step}] {phase_name} ... started")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        mem = format_gpu_status(policy_gpu, adversary_gpu)
        logger.info(
            f"  [step {step}] {phase_name} ... done ({elapsed:.2f}s) | {mem}"
        )


# running averages tracker

class MetricsTracker:
    """tracks running averages of key training metrics over a sliding window."""

    def __init__(self, window: int = 50):
        self._window = window
        self._data: dict[str, deque] = {}

    def update(self, metrics: dict[str, float]) -> None:
        for key, val in metrics.items():
            if key not in self._data:
                self._data[key] = deque(maxlen=self._window)
            self._data[key].append(val)

    def avg(self, key: str) -> float:
        vals = self._data.get(key)
        if not vals:
            return 0.0
        return sum(vals) / len(vals)

    def summary(self) -> dict[str, float]:
        return {k: self.avg(k) for k in self._data}


# progress display

def print_progress_header() -> None:
    """print the table header for training progress."""
    header = (
        f"{'Step':>6} | {'Loss':>8} | {'GRPO':>7} | {'Robust':>7} | "
        f"{'Acc':>5} | {'F1':>5} | {'AdvU':>6} | {'Tier':>4} | {'Type':>22} | "
        f"{'Step/s':>7} | {'ETA':>10}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))


def print_progress_row(
    step: int,
    max_steps: int,
    metrics: dict,
    tracker: MetricsTracker,
    tier: int,
    elapsed_total: float,
    steps_done: int,
) -> None:
    """print a single progress row."""
    # compute ETA
    if steps_done > 0:
        sps = steps_done / max(elapsed_total, 1e-6)
        remaining = max_steps - step
        eta_seconds = remaining / max(sps, 1e-6)
        eta_str = str(timedelta(seconds=int(eta_seconds)))
        sps_str = f"{sps:.3f}"
    else:
        eta_str = "N/A"
        sps_str = "N/A"

    row = (
        f"{step:>6} | "
        f"{tracker.avg('total_loss'):>8.4f} | "
        f"{tracker.avg('grpo_loss'):>7.4f} | "
        f"{tracker.avg('robust_loss'):>7.4f} | "
        f"{tracker.avg('accuracy'):>5.2f} | "
        f"{tracker.avg('f1'):>5.3f} | "
        f"{tracker.avg('adversary_utility'):>6.3f} | "
        f"T{tier:>2} | "
        f"{metrics.get('corruption_type', '?'):>22} | "
        f"{sps_str:>7} | "
        f"{eta_str:>10}"
    )
    print(row)


# pre-flight checks

def run_preflight_checks(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> bool:
    """run pre-flight checks before training starts. returns True if all pass."""
    print("\n" + "=" * 60)
    print("PRE-FLIGHT CHECKS")
    print("=" * 60)
    all_ok = True

    # ---- check 1: imports ----
    print("\n[check 1/6] Verifying imports ... ", end="", flush=True)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import get_peft_model, LoraConfig
        from datasets import load_from_disk
        from src.config import MODEL_PATH, ADVERSARY_MODEL_PATH, DATASET_PATH
        from src.models import load_policy_model, load_adversary_model
        from src.stackelberg_trainer import _run_one_step
        from src.data_utils import get_dataset
        from src.game_state import WeaknessProfile, HistoryBuffer, CurriculumManager
        from src.generation import generate_responses, select_median_response
        from src.adversary import AdversaryAgent
        from src.correction import generate_correction
        from src.advantage import compute_advantage, compute_adversary_utility
        from src.loss import compute_grpo_loss, compute_robust_loss, compute_total_loss
        from src.equilibrium import EquilibriumDetector
        from src.reward_functions import score_response
        from src.prompts import build_correction_prompt
        print("OK")
    except ImportError as e:
        print(f"FAILED\n  Missing import: {e}")
        logger.error(f"Import check failed: {e}")
        all_ok = False
        return all_ok  # can't continue without imports

    # ---- check 2: GPU availability ----
    split_mode = args.adversary_socket is not None
    if split_mode:
        needed = {args.policy_gpu}
        print(f"\n[check 2/6] Verifying GPU availability (split mode, need GPU {args.policy_gpu}) ... ",
              end="", flush=True)
    else:
        needed = {args.policy_gpu, args.adversary_gpu}
        print(f"\n[check 2/6] Verifying GPU availability (need GPUs {args.policy_gpu} and {args.adversary_gpu}) ... ",
              end="", flush=True)
    if not torch.cuda.is_available():
        print("FAILED\n  CUDA is not available.")
        logger.error("CUDA is not available.")
        all_ok = False
    else:
        num_gpus = torch.cuda.device_count()
        if max(needed) >= num_gpus:
            print(f"FAILED\n  Requested GPU IDs {needed} but only {num_gpus} GPU(s) detected.")
            logger.error(f"Requested GPU IDs {needed} but only {num_gpus} GPU(s) available.")
            all_ok = False
        else:
            for gid in sorted(needed):
                props = torch.cuda.get_device_properties(gid)
                mem_gb = props.total_memory / (1024 ** 3)
                print(f"\n    GPU {gid}: {props.name} — {mem_gb:.1f} GB", end="")
                if mem_gb < 8:
                    print(f" (WARNING: < 8 GB, may OOM)", end="")
                    logger.warning(f"GPU {gid} has only {mem_gb:.1f} GB VRAM.")
            print(" ... OK")

    # ---- check 3: model files ----
    print(f"\n[check 3/6] Verifying model files ... ", end="", flush=True)
    models_ok = True
    model_checks = [("Policy", args.policy_model)]
    if not split_mode:
        model_checks.append(("Adversary", args.adversary_model))
    for label, path in model_checks:
        if not os.path.isdir(path):
            print(f"\n  FAILED: {label} model directory not found: {path}")
            logger.error(f"{label} model directory not found: {path}")
            models_ok = False
            all_ok = False
        else:
            # check for essential files
            has_config = os.path.isfile(os.path.join(path, "config.json"))
            has_weights = (
                os.path.isfile(os.path.join(path, "model.safetensors"))
                or os.path.isfile(os.path.join(path, "pytorch_model.bin"))
                or any(f.startswith("model-") and f.endswith(".safetensors")
                       for f in os.listdir(path) if os.path.isfile(os.path.join(path, f)))
            )
            if not has_config:
                print(f"\n  WARNING: {label} model missing config.json at {path}")
                logger.warning(f"{label} model missing config.json")
            if not has_weights:
                print(f"\n  WARNING: {label} model missing weight files at {path}")
                logger.warning(f"{label} model missing weight files")
    if models_ok:
        print("OK")

    # ---- check 4: dataset ----
    print(f"\n[check 4/6] Verifying dataset at {args.dataset} ... ", end="", flush=True)
    try:
        from src.data_utils import get_dataset
        ds = get_dataset(args.dataset)
        n = len(ds)
        if n == 0:
            print(f"FAILED\n  Dataset loaded but is empty.")
            logger.error("Dataset loaded but contains 0 examples.")
            all_ok = False
        else:
            print(f"OK ({n} examples)")
    except Exception as e:
        print(f"FAILED\n  {e}")
        logger.error(f"Dataset loading failed: {e}")
        all_ok = False

    # ---- check 5: model forward pass (policy) ----
    print(f"\n[check 5/6] Smoke-testing policy model forward pass on GPU {args.policy_gpu} ... ",
          end="", flush=True)
    if all_ok:
        try:
            _policy_model, _policy_tok = _load_policy_to_gpu(args.policy_gpu, args.policy_model)
            _test_ids = _policy_tok("Hello", return_tensors="pt")["input_ids"].to(f"cuda:{args.policy_gpu}")
            with torch.no_grad():
                _out = _policy_model(_test_ids)
            assert _out.logits is not None
            del _policy_model, _policy_tok, _test_ids, _out
            torch.cuda.empty_cache()
            print("OK")
        except Exception as e:
            print(f"FAILED\n  {e}")
            logger.error(f"Policy model forward pass failed: {e}")
            all_ok = False

    # ---- check 6: model forward pass (adversary) ----
    if split_mode:
        print(f"\n[check 6/6] Adversary on remote socket — skipped (will ping before training)")
    else:
        print(f"\n[check 6/6] Smoke-testing adversary model forward pass on GPU {args.adversary_gpu} ... ",
              end="", flush=True)
        if all_ok:
            try:
                _adv_model, _adv_tok = _load_adversary_to_gpu(args.adversary_gpu, args.adversary_model)
                _test_ids = _adv_tok("Hello", return_tensors="pt")["input_ids"].to(f"cuda:{args.adversary_gpu}")
                with torch.no_grad():
                    _out = _adv_model(_test_ids)
                assert _out.logits is not None
                del _adv_model, _adv_tok, _test_ids, _out
                torch.cuda.empty_cache()
                print("OK")
            except Exception as e:
                print(f"FAILED\n  {e}")
                logger.error(f"Adversary model forward pass failed: {e}")
                all_ok = False

    # ---- summary ----
    print("\n" + "-" * 60)
    if all_ok:
        print("All pre-flight checks PASSED.")
    else:
        print("Some pre-flight checks FAILED. Review the output above.")
    print("-" * 60 + "\n")

    return all_ok


# model loading with explicit GPU placement

def _load_policy_to_gpu(gpu_id: int, model_path: str):
    """load the policy model onto a specific GPU with QLoRA adapters.

    mirrors src.models.load_policy_model() but pins to a specific GPU.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model
    from src.config import get_bnb_config, get_lora_config

    print(f"[models] Loading policy tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[models] Loading policy model (4-bit + QLoRA) -> cuda:{gpu_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=get_bnb_config(),
        device_map={"": gpu_id},
        trust_remote_code=True,
    )
    model.config.use_cache = False  # need this off for gradient checkpointing to work
    model = get_peft_model(model, get_lora_config())
    model.print_trainable_parameters()

    return model, tokenizer


def _load_adversary_to_gpu(gpu_id: int, model_path: str):
    """load the adversary model onto a specific GPU. inference-only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.config import get_bnb_config

    print(f"[models] Loading adversary tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[models] Loading adversary model (4-bit, inference-only) -> cuda:{gpu_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=get_bnb_config(),
        device_map={"": gpu_id},
        trust_remote_code=True,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    return model, tokenizer


# checkpointing

def find_latest_checkpoint(log_dir: str) -> Optional[tuple[str, int]]:
    """find the latest checkpoint. returns (path, step) or None."""
    if not os.path.isdir(log_dir):
        return None

    checkpoints = []
    for name in os.listdir(log_dir):
        if name.startswith("checkpoint-"):
            try:
                step_num = int(name.split("-")[1])
                full_path = os.path.join(log_dir, name)
                if os.path.isdir(full_path):
                    checkpoints.append((full_path, step_num))
            except (ValueError, IndexError):
                continue

    if not checkpoints:
        return None

    # return the one with the highest step number
    checkpoints.sort(key=lambda x: x[1], reverse=True)
    return checkpoints[0]


def save_checkpoint(
    policy_model,
    policy_tokenizer,
    optimizer,
    step: int,
    log_dir: str,
    tracker: MetricsTracker,
    logger: logging.Logger,
    label: str = "periodic",
) -> str:
    """save a full checkpoint (model + optimizer + training state). returns the dir path."""
    ckpt_dir = os.path.join(log_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger.info(f"[save] Saving {label} checkpoint to {ckpt_dir}")

    # save LoRA adapter weights + tokenizer
    policy_model.save_pretrained(ckpt_dir)
    policy_tokenizer.save_pretrained(ckpt_dir)

    # save optimizer state
    import torch
    optimizer_path = os.path.join(ckpt_dir, "optimizer.pt")
    torch.save(optimizer.state_dict(), optimizer_path)

    # save training state metadata
    state = {
        "step": step,
        "timestamp": datetime.now().isoformat(),
        "metrics_summary": tracker.summary(),
        "label": label,
    }
    state_path = os.path.join(ckpt_dir, "training_state.json")
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2, default=str)

    logger.info(f"[save] Checkpoint saved: step={step}, label={label}")
    return ckpt_dir


def load_checkpoint_state(ckpt_dir: str) -> dict:
    state_path = os.path.join(ckpt_dir, "training_state.json")
    if os.path.isfile(state_path):
        with open(state_path, "r") as f:
            return json.load(f)
    return {}


# graceful shutdown handler

class GracefulShutdown:
    """handles SIGINT/SIGTERM — saves a checkpoint before dying."""

    def __init__(self):
        self.should_stop = False
        self._original_sigint = signal.getsignal(signal.SIGINT)
        self._original_sigterm = signal.getsignal(signal.SIGTERM)

    def install(self):
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum, frame):
        sig_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
        print(f"\n[shutdown] Received {sig_name} — will save checkpoint and exit after current step.")
        self.should_stop = True

    def restore(self):
        signal.signal(signal.SIGINT, self._original_sigint)
        signal.signal(signal.SIGTERM, self._original_sigterm)


# main training loop

def train(args: argparse.Namespace, wandb_logger=None) -> None:
    """run the full Stackelberg GRPO training loop on dual GPUs."""
    import torch
    from torch.utils.data import DataLoader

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
    from src.stackelberg_trainer import _run_one_step, set_seed
    from src.data_utils import get_dataset
    from src.game_state import WeaknessProfile, HistoryBuffer, CurriculumManager
    from src.adversary import AdversaryAgent
    from src.equilibrium import EquilibriumDetector

    # resolve config — hope we have enough VRAM
    log_dir = args.log_dir or OUTPUT_DIR
    max_steps = args.max_steps or STACKELBERG_MAX_STEPS
    policy_gpu = args.policy_gpu
    adversary_gpu = args.adversary_gpu

    logger = setup_logging(log_dir)

    # banner
    print("\n" + "=" * 70)
    print("  STACKELBERG GAME GRPO TRAINING — DUAL-GPU RUNNER")
    print("=" * 70)
    print(f"  Policy model:   {args.policy_model}")
    print(f"  Adversary model:{args.adversary_model}")
    print(f"  Dataset:        {args.dataset}")
    print(f"  Policy GPU:     cuda:{policy_gpu}")
    print(f"  Adversary GPU:  cuda:{adversary_gpu}")
    print(f"  Max steps:      {max_steps}")
    print(f"  Log directory:  {log_dir}")
    print(f"  Resume:         {args.resume}")
    print(f"  Batch size:     {STACKELBERG_BATCH_SIZE} (x{STACKELBERG_GRAD_ACCUM} accum = "
          f"{STACKELBERG_BATCH_SIZE * STACKELBERG_GRAD_ACCUM} effective)")
    print(f"  Learning rate:  {STACKELBERG_LR}")
    print(f"  Seed:           {SEED}")
    print("=" * 70 + "\n")

    # start_step used by wandb config and resume logic below
    start_step = 0

    # wandb init (before model loading so it captures the full run)
    if wandb_logger is not None:
        from src.config import (
            LAMBDA_STD, LAMBDA_ROBUST,
            HISTORY_BUFFER_SIZE, EQUILIBRIUM_WINDOW, T1, T2, T3,
        )
        wandb_config = {
            "max_steps": max_steps,
            "learning_rate": STACKELBERG_LR,
            "batch_size": STACKELBERG_BATCH_SIZE,
            "grad_accum": STACKELBERG_GRAD_ACCUM,
            "effective_batch_size": STACKELBERG_BATCH_SIZE * STACKELBERG_GRAD_ACCUM,
            "num_generations": NUM_GENERATIONS,
            "seed": SEED,
            "lambda_adv": LAMBDA_ADV,
            "mu_teach": MU_TEACH,
            "lambda_std": LAMBDA_STD,
            "lambda_robust": LAMBDA_ROBUST,
            "strategy": "UCB1",
            "history_buffer_size": HISTORY_BUFFER_SIZE,
            "equilibrium_window": EQUILIBRIUM_WINDOW,
            "curriculum_t1": T1, "curriculum_t2": T2, "curriculum_t3": T3,
            "policy_model": os.path.basename(args.policy_model),
            "adversary_model": os.path.basename(args.adversary_model),
            "policy_gpu": policy_gpu,
            "adversary_gpu": adversary_gpu,
            "resumed_from_step": start_step if args.resume else 0,
        }
        run_name = f"stackelberg-step{start_step}-{datetime.now().strftime('%m%d-%H%M')}"
        wandb_logger.init(config=wandb_config, run_name=run_name, log_dir=log_dir)

    # set seed
    set_seed(SEED)

    # load models onto their respective GPUs  # this takes forever
    logger.info(f"Loading policy model -> cuda:{policy_gpu}")
    policy_model, policy_tokenizer = _load_policy_to_gpu(policy_gpu, args.policy_model)

    # load adversary — either local (dual-GPU) or remote (split-job)
    if args.adversary_socket:
        from src.adversary_client import AdversaryClient
        logger.info(f"Connecting to adversary server at {args.adversary_socket}")
        adv_client = AdversaryClient(args.adversary_socket)
        if not adv_client.ping():
            raise RuntimeError(f"Cannot reach adversary server at {args.adversary_socket}")
        logger.info("Adversary server connection OK")
    else:
        logger.info(f"Loading adversary model -> cuda:{adversary_gpu}")
        adversary_model, adversary_tokenizer = _load_adversary_to_gpu(adversary_gpu, args.adversary_model)

    # load dataset
    logger.info("Loading dataset")
    dataset = get_dataset(args.dataset)
    logger.info(f"Dataset loaded: {len(dataset)} examples")

    dataloader = DataLoader(
        dataset,
        batch_size=STACKELBERG_BATCH_SIZE,
        shuffle=True,
    )

    # initalize game state
    weakness_profile = WeaknessProfile()
    history_buffer = HistoryBuffer()
    curriculum = CurriculumManager()
    equilibrium_detector = EquilibriumDetector()

    if args.adversary_socket:
        adversary = AdversaryAgent(backend=adv_client, curriculum=curriculum)
    else:
        adversary = AdversaryAgent(
            model=adversary_model,
            tokenizer=adversary_tokenizer,
            curriculum=curriculum,
        )

    # optimiser — only the LoRA adapters, not sure if this is the best way
    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=STACKELBERG_LR)

    # resume from checkpoint if requested
    if args.resume:
        ckpt_info = find_latest_checkpoint(log_dir)
        if ckpt_info is not None:
            ckpt_path, ckpt_step = ckpt_info
            logger.info(f"Resuming from checkpoint: {ckpt_path} (step {ckpt_step})")

            # load LoRA adapter weights
            from peft import PeftModel
            policy_model = PeftModel.from_pretrained(
                policy_model.base_model.model, ckpt_path,
                device_map={"": policy_gpu},
            )
            policy_model.train()

            # load optimizer state
            opt_path = os.path.join(ckpt_path, "optimizer.pt")
            if os.path.isfile(opt_path):
                opt_state = torch.load(opt_path, map_location=f"cuda:{policy_gpu}")
                optimizer.load_state_dict(opt_state)
                logger.info("Optimizer state restored.")
                del opt_state
            else:
                logger.warning("No optimizer state found in checkpoint; starting optimizer fresh.")

            start_step = ckpt_step
            logger.info(f"Resuming training from step {start_step}")
        else:
            logger.warning("--resume specified but no checkpoint found. Starting from scratch.")

    # training state
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "training_log.jsonl")
    log_file = open(log_path, "a", encoding="utf-8")

    tracker = MetricsTracker(window=50)
    reward_history: list[float] = []

    # error tracking
    consecutive_errors = 0
    max_consecutive_errors = 20
    total_errors = 0

    # graceful shutdown handler
    shutdown = GracefulShutdown()
    shutdown.install()

    # training loop
    global_step = start_step
    training_start_time = time.perf_counter()
    steps_completed_this_run = 0

    policy_model.train()
    print_progress_header()

    logger.info(f"Starting training: steps {start_step} -> {max_steps}")

    try:
        for epoch in range(10000):  # effectively infinite; we break on max_steps
            for batch in dataloader:
                if global_step >= max_steps or shutdown.should_stop:
                    break

                prompts = batch["prompt"]
                solutions = batch["solution"]

                for idx in range(len(solutions)):
                    if global_step >= max_steps or shutdown.should_stop:
                        break

                    prompt_msgs = prompts[idx] if isinstance(prompts[idx], list) else json.loads(prompts[idx])
                    solution = solutions[idx]

                    step_start = time.perf_counter()

                    try:
                        # run one full Stackelberg game step — this handles
                        # all 8 phases internally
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

                        consecutive_errors = 0  # reset on success

                        # corruption parse failed — skip this step
                        if step_metrics is None:
                            global_step += 1
                            continue

                    except torch.cuda.OutOfMemoryError as e:
                        # OOM is special — try to recover by clearing cache
                        torch.cuda.empty_cache()
                        consecutive_errors += 1
                        total_errors += 1
                        step_elapsed = time.perf_counter() - step_start
                        logger.error(
                            f"[step {global_step}] OOM error ({step_elapsed:.1f}s). "
                            f"Consecutive errors: {consecutive_errors}/{max_consecutive_errors}. "
                            f"Cleared CUDA cache. | {traceback.format_exc()}"
                        )
                        print(
                            f"  [step {global_step}] ** OOM ERROR ** — cleared cache, skipping. "
                            f"({consecutive_errors}/{max_consecutive_errors} consecutive)"
                        )

                        if consecutive_errors >= max_consecutive_errors:
                            logger.critical(
                                f"Stopping: {max_consecutive_errors} consecutive errors."
                            )
                            print(f"\n** FATAL: {max_consecutive_errors} consecutive errors. Stopping. **\n")
                            # save emergency checkpoint before exit
                            save_checkpoint(
                                policy_model, policy_tokenizer, optimizer,
                                global_step, log_dir, tracker, logger, label="emergency-oom",
                            )
                            return

                        global_step += 1
                        continue

                    except Exception as e:
                        consecutive_errors += 1
                        total_errors += 1
                        step_elapsed = time.perf_counter() - step_start
                        logger.error(
                            f"[step {global_step}] Error in training step ({step_elapsed:.1f}s): "
                            f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                        )
                        print(
                            f"  [step {global_step}] ** ERROR: {type(e).__name__}: {e} ** "
                            f"({consecutive_errors}/{max_consecutive_errors} consecutive)"
                        )

                        if consecutive_errors >= max_consecutive_errors:
                            logger.critical(
                                f"Stopping: {max_consecutive_errors} consecutive errors."
                            )
                            print(f"\n** FATAL: {max_consecutive_errors} consecutive errors. Stopping. **\n")
                            save_checkpoint(
                                policy_model, policy_tokenizer, optimizer,
                                global_step, log_dir, tracker, logger, label="emergency-error",
                            )
                            return

                        global_step += 1
                        continue

                    # step succeeded — record and display
                    step_elapsed = time.perf_counter() - step_start
                    steps_completed_this_run += 1
                    elapsed_total = time.perf_counter() - training_start_time

                    # update metrics tracker
                    tracker.update({
                        "total_loss": step_metrics.get("total_loss", 0.0),
                        "grpo_loss": step_metrics.get("grpo_loss", 0.0),
                        "robust_loss": step_metrics.get("robust_loss", 0.0),
                        "accuracy": 1.0 if step_metrics.get("final_answer_correct", False) else 0.0,
                        "f1": step_metrics.get("f1", 0.0),
                        "adversary_utility": step_metrics.get("adversary_utility", 0.0),
                        "step_time": step_elapsed,
                    })

                    # feed to equilibrium detector
                    equilibrium_detector.record({
                        "adversary_reward": step_metrics.get("adversary_utility", 0),
                        "model_accuracy": 1.0 if step_metrics.get("final_answer_correct", False) else 0.0,
                        "detection_f1": step_metrics.get("f1", 0),
                        "corruption_type": step_metrics.get("corruption_type", ""),
                    })

                    # periodic logging
                    current_tier = curriculum.get_tier(global_step)
                    if (global_step + 1) % LOG_STEPS == 0:
                        print_progress_row(
                            step=global_step + 1,
                            max_steps=max_steps,
                            metrics=step_metrics,
                            tracker=tracker,
                            tier=current_tier,
                            elapsed_total=elapsed_total,
                            steps_done=steps_completed_this_run,
                        )
                        mem_status = format_gpu_status(policy_gpu, adversary_gpu)
                        logger.info(f"[step {global_step + 1}] {mem_status}")

                    # write metrics to JSONL log
                    log_entry = {
                        "step": global_step,
                        "timestamp": datetime.now().isoformat(),
                        "step_time_s": round(step_elapsed, 3),
                        "curriculum_tier": current_tier,
                        **{k: (v if not isinstance(v, torch.Tensor) else v.item())
                           for k, v in step_metrics.items()},
                    }
                    log_file.write(json.dumps(log_entry, default=str) + "\n")
                    log_file.flush()

                    # wandb step logging
                    if wandb_logger is not None:
                        wandb_logger.log({
                            "loss/total": step_metrics.get("total_loss", 0.0),
                            "loss/grpo": step_metrics.get("grpo_loss", 0.0),
                            "loss/robust": step_metrics.get("robust_loss", 0.0),
                            "game/correctly_detected": float(step_metrics.get("correctly_detected", False)),
                            "game/corrected_well": float(step_metrics.get("corrected_well", False)),
                            "game/final_answer_correct": float(step_metrics.get("final_answer_correct", False)),
                            "game/adversary_utility": step_metrics.get("adversary_utility", 0.0),
                            "reward/advantage_total": step_metrics.get("advantage_total", 0.0),
                            "reward/r_corrected": step_metrics.get("r_corrected", 0.0),
                            "reward/r_mean": step_metrics.get("r_mean", 0.0),
                            "quality/f1": step_metrics.get("f1", 0.0),
                            "quality/precision": step_metrics.get("precision", 0.0),
                            "quality/recall": step_metrics.get("recall", 0.0),
                            "curriculum/tier": current_tier,
                            "curriculum/severity": step_metrics.get("severity", 0.0),
                            "system/step_time_s": step_elapsed,
                        }, step=global_step)

                    # periodic checkpoint
                    if (global_step + 1) % SAVE_STEPS == 0:
                        save_checkpoint(
                            policy_model, policy_tokenizer, optimizer,
                            global_step + 1, log_dir, tracker, logger, label="periodic",
                        )

                    # equilibrium check
                    reached, is_good = equilibrium_detector.check()
                    if reached:
                        if is_good:
                            print(f"\n{'=' * 60}")
                            print(f"  GOOD EQUILIBRIUM reached at step {global_step + 1}!")
                            print(f"{'=' * 60}\n")
                            logger.info(f"Good equilibrium reached at step {global_step + 1}.")
                            # log equilibrium event
                            eq_entry = {"step": global_step, "event": "good_equilibrium",
                                        "timestamp": datetime.now().isoformat()}
                            log_file.write(json.dumps(eq_entry) + "\n")
                            log_file.flush()
                            if wandb_logger is not None:
                                wandb_logger.log({"equilibrium/good": 1.0}, step=global_step)
                            global_step = max_steps  # break out
                            break
                        else:
                            print(f"\n  [equilibrium] Bad equilibrium at step {global_step + 1}"
                                  f" — advancing curriculum")
                            logger.info(
                                f"Bad equilibrium at step {global_step + 1}; advancing curriculum."
                            )
                            # log equilibrium event
                            eq_entry = {"step": global_step, "event": "bad_equilibrium",
                                        "timestamp": datetime.now().isoformat()}
                            log_file.write(json.dumps(eq_entry) + "\n")
                            log_file.flush()
                            if wandb_logger is not None:
                                wandb_logger.log({"equilibrium/bad": 1.0}, step=global_step)
                            curriculum.advance()
                            equilibrium_detector.reset()

                    global_step += 1

            if global_step >= max_steps or shutdown.should_stop:
                break

    finally:
        # always save on exit
        log_file.close()

        if shutdown.should_stop:
            label = "interrupted"
            print(f"\n[shutdown] Saving checkpoint before exit (step {global_step})...")
        else:
            label = "final"

        save_checkpoint(
            policy_model, policy_tokenizer, optimizer,
            global_step, log_dir, tracker, logger, label=label,
        )

        # also save a clean "final" copy if training completed normally
        if not shutdown.should_stop and global_step >= max_steps:
            final_dir = os.path.join(log_dir, "final")
            os.makedirs(final_dir, exist_ok=True)
            logger.info(f"[save] Saving final model to {final_dir}")
            policy_model.save_pretrained(final_dir)
            policy_tokenizer.save_pretrained(final_dir)

        # summary
        elapsed_total = time.perf_counter() - training_start_time
        elapsed_str = str(timedelta(seconds=int(elapsed_total)))

        print("\n" + "=" * 70)
        print("  TRAINING SUMMARY")
        print("=" * 70)
        print(f"  Steps completed: {steps_completed_this_run} "
              f"(global step: {start_step} -> {global_step})")
        print(f"  Total wall time: {elapsed_str}")
        if steps_completed_this_run > 0:
            sps = steps_completed_this_run / elapsed_total
            print(f"  Throughput:      {sps:.3f} steps/sec "
                  f"({1/sps:.1f} sec/step)")
        print(f"  Total errors:    {total_errors}")
        print(f"  Final averages:")
        summary = tracker.summary()
        for key in ["total_loss", "grpo_loss", "robust_loss", "accuracy", "f1"]:
            if key in summary:
                print(f"    {key:>16}: {summary[key]:.4f}")
        print(f"  Output:          {log_dir}")
        if shutdown.should_stop:
            print(f"  Exit reason:     interrupted (signal)")
        elif global_step >= max_steps:
            print(f"  Exit reason:     max_steps reached ({max_steps})")
        print("=" * 70 + "\n")

        # finalize wandb
        if wandb_logger is not None:
            wandb_logger.finish()

        shutdown.restore()


# entry point

def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    # resolve paths early so pre-flight checks can use them
    if args.log_dir is None:
        from src.config import OUTPUT_DIR
        args.log_dir = OUTPUT_DIR
    if args.policy_model is None:
        from src.config import MODEL_PATH
        args.policy_model = MODEL_PATH
    if args.adversary_model is None:
        from src.config import ADVERSARY_MODEL_PATH
        args.adversary_model = ADVERSARY_MODEL_PATH
    if args.dataset is None:
        from src.config import DATASET_PATH
        args.dataset = DATASET_PATH

    logger = setup_logging(args.log_dir)

    # pre-flight checks
    preflight_ok = run_preflight_checks(args, logger)

    if args.dry_run:
        if preflight_ok:
            print("Dry run complete. All checks passed. Ready to train.")
            sys.exit(0)
        else:
            print("Dry run complete. Some checks FAILED.")
            sys.exit(1)

    if not preflight_ok:
        print("Pre-flight checks failed. Fix the issues above, or run with --dry-run to diagnose.")
        sys.exit(1)

    # run training
    from src.wandb_logger import WandbLogger
    wandb_logger = WandbLogger(mode=args.wandb_mode)
    train(args, wandb_logger)


if __name__ == "__main__":
    main()
