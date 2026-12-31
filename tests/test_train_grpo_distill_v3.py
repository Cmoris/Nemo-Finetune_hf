import contextlib
import io
import unittest

import torch
from torch.utils.data import DataLoader, Dataset
from train_grpo_distill_v3 import (build_data_loader, draw_iteration_indices, ReplayBatchSampler,
    build_policy, parse_args, sample_training_batches, token_distillation_loss)


class AugmentedDataset(Dataset):
    """Exercise all worker RNGs without audio files or downloads."""

    def __len__(self):
        return 12

    def __getitem__(self, index):
        return {"input_features": torch.full(
            (4, 8), index + random.random() + float(np.random.random()) + torch.rand(()).item()),
            "labels": torch.tensor([3, 2])}


class MultiBatchForwardTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.dataset = [
            {"input_features": torch.full((4, 8), float(index)),
             "labels": torch.tensor([3] * (index % 3 + 1) + [2])}
            for index in range(12)
        ]

    @staticmethod
    def collator(features):
        return {
            "input_features": torch.stack([item["input_features"] for item in features]),
            "labels": torch.nn.utils.rnn.pad_sequence(
                [item["labels"] for item in features], batch_first=True, padding_value=-100),
        }

    def args(self, *extra):
        return parse_args([
            "--reward_data", "dataset/reward.json", "--device", "cpu",
            "--qformer_hidden_size", "8", "--qformer_heads", "2",
            "--qformer_layers", "1", "--qformer_ffn_dim", "16",
            "--num_generations", "2", *extra,
        ])

    def test_cli_validation(self):
        self.assertFalse(hasattr(self.args(), "batches_per_forward"))
        self.assertEqual(self.args("--per_device_train_batch_size", "8").per_device_train_batch_size, 8)
        for value in ("0", "-1"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args("--per_device_train_batch_size", value)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--batches_per_forward", "2")
        self.assertEqual(self.args().num_workers, 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--num_workers", "-1")
        self.assertEqual(self.args().policy_update_steps, 4)
        for option, value in (("--policy_update_steps", "0"),
                              ("--policy_update_steps", "-1"), ("--num_generations", "1")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(option, value)

    def test_validation_loader_keeps_order_and_final_partial_batch(self):
        loader = build_data_loader(self.dataset, self.collator, batch_size=5)
        self.assertIsInstance(loader, DataLoader)
        model_rng = torch.get_rng_state().clone()
        batches = list(loader)
        self.assertEqual([len(batch["labels"]) for batch in batches], [5, 5, 2])
        actual = torch.cat([batch["input_features"][:, 0, 0] for batch in batches])
        torch.testing.assert_close(actual, torch.arange(12, dtype=torch.float))
        torch.testing.assert_close(torch.get_rng_state(), model_rng)

    def test_multiworker_resume_reproduces_augmentation_and_indices(self):
        generator = torch.Generator().manual_seed(123)
        # Simulate one completed iteration, followed by checkpointing data_rng.
        sample_training_batches(self.dataset, self.collator, generator, 2, 2)
        saved = generator.get_state().clone()
        model_rng = torch.get_rng_state().clone()
        import multiprocessing
        try:
            left, right = multiprocessing.Pipe(duplex=False)
        except PermissionError as exc:
            self.skipTest(f"Worker pipes unavailable: {exc}")
        left.close()
        right.close()
        first = sample_training_batches(
            AugmentedDataset(), self.collator, generator, 2, 2, num_workers=1)
        expected_rng = generator.get_state().clone()
        generator.set_state(saved)
        resumed = sample_training_batches(
            AugmentedDataset(), self.collator, generator, 2, 2, num_workers=1)
        for left, right in zip(first, resumed):
            for key in left:
                torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
        torch.testing.assert_close(generator.get_state(), expected_rng)
        torch.testing.assert_close(torch.get_rng_state(), model_rng)

    def test_batch_size_and_padding(self):
        batches = sample_training_batches(
            self.dataset, self.collator, torch.Generator().manual_seed(42),
            count=2, batch_size=6)
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(batch["input_features"].shape, (6, 4, 8))
            indices = batch["input_features"][:, 0, 0].long().tolist()
            expected = self.collator([self.dataset[index] for index in indices])
            torch.testing.assert_close(batch["labels"], expected["labels"])
        self.assertTrue(any(batch["labels"].eq(-100).any() for batch in batches))

    def test_default_matches_original_sampling_and_rng(self):
        original_rng = torch.Generator().manual_seed(123)
        merged_rng = torch.Generator().manual_seed(123)
        original = [self.collator([self.dataset[index] for index in torch.randint(
            len(self.dataset), (2,), generator=original_rng).tolist()]) for _ in range(3)]
        actual = sample_training_batches(self.dataset, self.collator, merged_rng, 3, 2)
        for left, right in zip(original, actual):
            for key in left:
                torch.testing.assert_close(left[key], right[key])
        torch.testing.assert_close(original_rng.get_state(), merged_rng.get_state())
