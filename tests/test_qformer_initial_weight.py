"""Offline regression tests for configurable v3 policy initialization."""

import contextlib
import io
from tests.paths import TemporaryDirectory
import unittest
from types import SimpleNamespace

import torch

from model.qformer_policy import DecoderQFormerPolicy, QFormerPolicyConfig
from train_grpo_distill_v3 import build_policy, parse_args


class InitialWeightTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.context = dict(student_hidden=torch.randn(2, 3, 4),
                            teacher_hidden=torch.randn(2, 3, 6),
                            mask=torch.ones(2, 3, dtype=torch.bool))

    def args(self, *extra):
        return parse_args([
            "--reward_data", "dataset/reward.json", "--device", "cpu",
            "--qformer_hidden_size", "8", "--qformer_heads", "2",
            "--qformer_layers", "1", "--qformer_ffn_dim", "16", *extra,
        ])

    def test_configured_mean_at_runtime_temperature(self):
        for temperature in (0.5, 1, 2, 5, 100):
            for mean in (0.01, 0.3, 0.5, 0.8, 0.99):
                with self.subTest(temperature=temperature, mean=mean):
                    args = self.args("--qformer_init_weight", str(mean),
                                     "--sampling_temperature", str(temperature))
                    policy = build_policy(args, SimpleNamespace(decoder_config=SimpleNamespace(hidden_size=4, max_position_embeddings=8)),
                                          SimpleNamespace(decoder_config=SimpleNamespace(hidden_size=6, max_position_embeddings=8)))
                    distribution = policy(**self.context, sampling_temperature=temperature)
                    torch.testing.assert_close(distribution.mean, torch.full((2, 3), mean))
                    self.assertTrue((distribution.concentration1 > 1).all())
                    self.assertTrue((distribution.concentration0 > 1).all())

    def test_default_preserves_original_distribution(self):
        policy = DecoderQFormerPolicy(QFormerPolicyConfig(4, 6, 8, 8, 1, 2, 16))
        for temperature in (1, 2, 100):
            before = policy(**self.context, sampling_temperature=temperature)
            policy.initialize_output(0.5, temperature)
            after = policy(**self.context, sampling_temperature=temperature)
            torch.testing.assert_close(before.concentration1, after.concentration1)
            torch.testing.assert_close(before.concentration0, after.concentration0)

    def test_checkpoint_loading_does_not_reinitialize(self):
        policy = DecoderQFormerPolicy(QFormerPolicyConfig(4, 6, 8, 8, 1, 2, 16))
        policy.initialize_output(0.3, 2)
        with TemporaryDirectory() as directory:
            policy.save_pretrained(directory)
            args = self.args("--qformer_model", directory, "--qformer_init_weight", "0.8",
                             "--sampling_temperature", "2")
            loaded = build_policy(args, SimpleNamespace(decoder_config=SimpleNamespace(hidden_size=4, max_position_embeddings=8)),
                                  SimpleNamespace(decoder_config=SimpleNamespace(hidden_size=6, max_position_embeddings=8)))
            torch.testing.assert_close(loaded(**self.context, sampling_temperature=2).mean,
                                       torch.full((2, 3), 0.3))

    def test_invalid_cli_values(self):
        for value in ("0", "1", "-0.1", "nan", "inf"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args("--qformer_init_weight", value)


if __name__ == "__main__":
    unittest.main()
