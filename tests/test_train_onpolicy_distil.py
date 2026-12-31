import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from train_onpolicy_distil import OnPolicyDistillationTrainer


class RolloutTest(unittest.TestCase):
    def test_restores_training_on_failure(self):
        model = torch.nn.Linear(1, 1)
        trainer = SimpleNamespace(loss_lambda=.5, sample_sequences=Mock(side_effect=RuntimeError("failed")))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            OnPolicyDistillationTrainer.compute_loss(trainer, model, {})
        self.assertTrue(model.training)

    def test_position_limit(self):
        model = Mock()
        model.config.decoder_config.max_position_embeddings = 10
        trainer = SimpleNamespace(accelerator=SimpleNamespace(unwrap_model=lambda m: m),
                                  generation_temperature=1., max_new_tokens=99, return_sampling_logps=False)
        prefix = torch.ones((2, 8), dtype=torch.long)
        _, length = OnPolicyDistillationTrainer.sample_sequences(trainer, model, {"prompt":prefix, "input_features":None, "attention_mask":None})
        self.assertEqual(length, 8)
        self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 2)
