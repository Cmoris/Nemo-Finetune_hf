import unittest
from types import SimpleNamespace

import torch
from train_ada_kd import AdaDistillationTrainer


class CurriculumTest(unittest.TestCase):
    def test_progress_detachment_and_extremes(self):
        trainer = SimpleNamespace(state=SimpleNamespace(global_step=0, max_steps=3),
                                  k_start=8, k_end=-8, teacher_loss_threshold=1)
        x = torch.tensor([-1e20, 1., 1e20], requires_grad=True)
        for step, expected in enumerate(([1., 0.367879, 0.], [0.367879]*3, [0., 0.367879, 1.])):
            trainer.state.global_step = step
            alpha = AdaDistillationTrainer.curriculum_alpha(trainer, x)
            self.assertFalse(alpha.requires_grad)
            torch.testing.assert_close(alpha, torch.tensor(expected), atol=1e-6, rtol=0)
