import unittest
import numpy as np
import os
import torch
from types import SimpleNamespace
from tests.paths import TemporaryDirectory
from model.transformer import ASRTransformerConfig, ASRTransformerForConditionalGeneration
from utils.data_utils import TransformerCollator
from train import parse_args
from transformers import Trainer, TrainingArguments

def tiny_model():
    return ASRTransformerForConditionalGeneration(ASRTransformerConfig(
        vocab_size=16, num_mel_bins=4, d_model=8,
        encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=16, decoder_ffn_dim=16, dropout=0.0,
        max_source_positions=8, max_target_positions=8,
        pad_token_id=2, bos_token_id=2, eos_token_id=2, decoder_start_token_id=1,
    ))


class TransformerTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_id=2, pad_token_id=2))
        self.collator = TransformerCollator(self.processor, 8, 8)
        self.samples = [
            {"input_features": torch.randn(4, 17), "labels": [3, 4, 2]},
            {"input_features": torch.randn(4, 9), "labels": [5, 2]},
        ]

    def test_mask_loss_padding_and_reload(self):
        batch = self.collator(self.samples)
        self.assertEqual(batch["attention_mask"].sum(1).tolist(), [17, 9])
        self.assertEqual(batch["labels"].tolist(), [[3, 4, 2], [5, 2, -100]])
        model = tiny_model()
        output = model(**batch)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        model.eval()
        with torch.no_grad():
            expected = model(**batch).logits
            single = model(**self.collator([self.samples[1]])).logits
        torch.testing.assert_close(expected[1, :2], single[0], atol=1e-6, rtol=1e-5)
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = ASRTransformerForConditionalGeneration.from_pretrained(directory).eval()
            with torch.no_grad():
                torch.testing.assert_close(expected, restored(**batch).logits)
                generated = restored.generate(
                    input_features=batch["input_features"],
                    attention_mask=batch["attention_mask"], max_new_tokens=2)
            self.assertEqual(generated.shape[0], 2)

    def test_trainer_train_evaluate_resume(self):
        with TemporaryDirectory() as directory:
            def make_trainer(steps):
                return Trainer(
                    model=tiny_model(), data_collator=self.collator,
                    train_dataset=self.samples, eval_dataset=self.samples,
                    args=TrainingArguments(
                        output_dir=directory, use_cpu=True, max_steps=steps,
                        per_device_train_batch_size=1, gradient_accumulation_steps=2,
                        per_device_eval_batch_size=2, eval_strategy="steps", eval_steps=1,
                        save_strategy="steps", save_steps=1, load_best_model_at_end=True,
                        metric_for_best_model="eval_loss", greater_is_better=False,
                        prediction_loss_only=True, remove_unused_columns=False,
                        label_names=["labels"], report_to="none", disable_tqdm=True,
                        warmup_steps=0.1,
                    ),
                )
            trainer = make_trainer(1)
            self.assertFalse(trainer.model_accepts_loss_kwargs)
            trainer.train()
            self.assertTrue(np.isfinite(trainer.evaluate()["eval_loss"]))
            restored = make_trainer(2)
            restored.train(resume_from_checkpoint=os.path.join(directory, "checkpoint-1"))
            self.assertEqual(restored.state.global_step, 2)
