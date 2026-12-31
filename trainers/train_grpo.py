"""Standalone Canary Trainer entry point, also usable with python -m."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_grpo import SpeechGRPOTrainer, grpo_loss, transcript_reward, main


def repetition_penalty(text, n=3, cap=0.5):
    tokens = text.split()
    grams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return min(cap, 1 - len(set(grams)) / len(grams)) if grams else 0.0


def calculate_rewards(references, completions, metric="wer", repetition_coef=0.0):
    if not references or len(completions) % len(references):
        raise ValueError("One group of hypotheses per audio is required")
    group = len(completions) // len(references)
    return [transcript_reward(references[i // group], text, metric) - repetition_coef * repetition_penalty(text)
            for i, text in enumerate(completions)]


def grpo_train_epoch(trainer, checkpoint=None):
    return trainer.train(resume_from_checkpoint=checkpoint)


if __name__ == "__main__":
    main()
