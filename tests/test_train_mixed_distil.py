import unittest
from unittest.mock import patch
from types import SimpleNamespace

from train_distil import DistillationTrainer
from train_mixed_distil import MixedDistillationTrainer


class MixedTest(unittest.TestCase):
    def test_reference_paths_skip_generation(self):
        for training, ratio, weight in ((False, .5, .5), (True, 0, .5), (True, 1, 1)):
            with self.subTest(training=training, ratio=ratio, weight=weight):
                trainer = object.__new__(MixedDistillationTrainer)
                trainer.on_policy_ratio, trainer.loss_lambda = ratio, weight
                with patch.object(DistillationTrainer, "compute_loss", return_value=7):
                    self.assertEqual(trainer.compute_loss(SimpleNamespace(training=training), {}), 7)

    def test_invalid_ratio(self):
        with self.assertRaises(ValueError):
            MixedDistillationTrainer(on_policy_ratio=1.1)
