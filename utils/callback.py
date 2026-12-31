"""HF Trainer callbacks for Canary adapter training."""
from transformers import TrainerCallback


class RankSchedule(TrainerCallback):
    """Update AdaLoRA after gradients are computed and before Trainer clears them."""
    def on_optimizer_step(self, args, state, control, model=None, **kwargs):
        model.base_model.update_and_allocate(state.global_step + 1)


class SavePeftModelCallback(TrainerCallback):
    """Persist language-specific SentencePiece artifacts next to adapter weights."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def on_save(self, args, state, control, **kwargs):
        if args.should_save:
            from pathlib import Path
            directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            self.tokenizer.save_pretrained(directory)
