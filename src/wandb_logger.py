"""wandb logging wrapper for the Stackelberg GRPO pipeline.

all wandb interaction is contained here. every public method is a no-op
when disabled or if wandb fails — training never crashes due to logging.
"""

from __future__ import annotations

import os
import sys


class WandbLogger:
    """thin, failure-safe wandb wrapper."""

    def __init__(self, mode: str = "disabled"):
        """mode: 'online', 'offline', or 'disabled'."""
        self._mode = mode
        self._run = None
        self._wandb = None

        if mode == "disabled":
            return

        try:
            import wandb
            self._wandb = wandb
        except ImportError:
            print(
                "[wandb] WARNING: wandb not installed. "
                "Install with `pip install wandb`. Continuing without wandb.",
                file=sys.stderr,
            )

    def init(self, config: dict, run_name: str, log_dir: str) -> None:
        """initialize a wandb run. no-op if disabled or wandb unavailable."""
        if self._wandb is None:
            return

        try:
            os.environ["WANDB_MODE"] = self._mode
            if self._mode == "offline":
                os.environ["WANDB_DIR"] = log_dir

            self._run = self._wandb.init(
                project="stackelberg-grpo",
                name=run_name,
                config=config,
                resume="allow",
                dir=log_dir,
            )
            print(f"[wandb] initialized ({self._mode} mode)")
        except Exception as e:
            print(
                f"[wandb] WARNING: init failed ({e}). Continuing without wandb.",
                file=sys.stderr,
            )
            self._run = None

    def log(self, metrics: dict, step: int) -> None:
        """log metrics for a training step. no-op if disabled."""
        if self._run is None:
            return
        try:
            self._run.log(metrics, step=step)
        except Exception:
            pass

    def finish(self) -> None:
        """finalize the wandb run. no-op if disabled."""
        if self._run is None:
            return
        try:
            self._run.finish()
        except Exception:
            pass

    @property
    def enabled(self) -> bool:
        return self._run is not None
