# Stackelberg Game GRPO Trainer

Adversarial training for math reasoning correction. A frozen adversary (Leader) corrupts solutions, a policy model (Follower) learns to detect and fix them.

## What This Does

Two LLMs play a sequential game on competition math problems:

1. **Policy model** (e.g. Qwen2.5-0.5B, trainable via QLoRA) generates solutions
2. **Adversary** (e.g. DeepSeek-R1-Distill-1.5B, frozen) corrupts a solution
3. **Policy** tries to detect and correct the corruption *without knowing what was changed*
4. **Adversary** judges the correction quality
5. **Policy** gets better through GRPO + robust loss on the feedback

The adversary picks corruption types using UCB1 bandits, focusing on what the policy is worst at. A curriculum unlocks harder corruption types over time. Training stops when equilibrium is detected.

## Project Structure

```
src/
  adversary.py        # adversary agent: UCB1 selection, corruption, judging
  advantage.py        # 3-component advantage (base, detection, correction)
  loss.py             # GRPO loss + robust correction loss
  equilibrium.py      # 3-criteria convergence detector with cooldown
  game_state.py       # WeaknessProfile, HistoryBuffer, CurriculumManager
  prompts.py          # all LLM prompt templates (corruption, correction, judge)
  stackelberg_trainer.py # 8-phase training step + simple training loop
  config.py           # hyperparams and lazy model configs
  models.py           # model loading (QLoRA policy, frozen adversary)
  generation.py       # response generation and median selection
  correction.py       # policy correction with structured output parsing
  reward_functions.py # accuracy + format scoring
  utils.py            # span F1, boxed answer extraction, JSON parsing
  data_utils.py       # HuggingFace dataset loading
  wandb_logger.py     # optional wandb integration
  adversary_server.py # Unix socket server for split-job mode
  adversary_client.py # client for remote adversary
  grpo_train.py       # vanilla GRPO trainer code baseline (no adversary)

train.py              # training entry point (dual-GPU, checkpointing, OOM recovery)

```

## Setup

- Python 3.10+
- CUDA GPU (8GB+ VRAM per model for Qwen2.5-0.5B & DeepSeek-R1-Distill-1.5B), depends on peft config
- Dependencies: `pip install -r requirements.txt`

Key modules usedd: PyTorch, Transformers, TRL, PEFT, bitsandbytes, wandb

## Models & Data

Creat the model & dataset directory and save them localy, could be configured through file arg

```
models/
  Qwen2.5-0.5B-Instruct/          # policy model
  DeepSeek-R1-Distill-Qwen-1.5B/  # adversary model
datasets/
  qwedsacf/competition_math/       # HuggingFace dataset (saved to disk)
```

## Quick Start

```bash

# dry run (checks GPU, models, dataset)
python train.py --dry-run

# train
python train.py --wandb disabled

# train with wandb loging
python train.py --wandb offline


```

## Overall flow

Each training step runs 8 phases:

1. **Generate** - policy produces 4 responses, pick the median
2. **Corrupt** - adversary picks a type (UCB1) and corrupts the response
3. **Correct** - policy detects/fixes errors without seeing the original
4. **Judge** - adversary scores detection precision, recall, correction quality
5. **Advantage** - compute base + detection (F1) + correction (difficulty-scaled) signals
6. **Loss** - GRPO loss (generation quality) + robust loss (correction quality)
7. **Update** - backprop through LoRA adapters, gradient accumulation
8. **State** - update weakness profile, history, check equilibrium

The adversary adapts by targeting corruption types the policy struggles with. The policy adapts by getting better at detecting those corruptions. Training converges when both sides stabilize.
