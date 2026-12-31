"""Standalone Canary Trainer entry point, also usable with python -m."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_distil import DistillationTrainer, TextBridge, distillation_loss, main


def train_epoch(trainer, checkpoint=None):
    return trainer.train(resume_from_checkpoint=checkpoint)


if __name__ == "__main__":
    main()
