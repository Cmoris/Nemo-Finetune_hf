from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from train_distil import distillation_loss, parse_args
from canary import STUDENT, TEACHER


class DistillationTests(unittest.TestCase):
    def test_mask_temperature_and_teacher_gradients(self):
        student = torch.randn(2, 3, 11, requires_grad=True)
        teacher = torch.randn(2, 3, 11, requires_grad=True)
        labels = torch.tensor([[1, 2, -100], [3, -100, -100]])
        mask = labels.ne(-100)
        expected = F.kl_div(F.log_softmax(student[mask] / 2, -1),
                            F.softmax(teacher[mask].detach() / 2, -1),
                            reduction="batchmean") * 4
        actual = distillation_loss(student, teacher, labels, 2)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(student.grad[~mask].abs().sum().item(), 0)
        empty = distillation_loss(student, teacher, torch.full_like(labels, -100))
        self.assertEqual(empty.item(), 0)
        empty.backward()

    def test_teacher_only_symbols_preserve_probability(self):
        from train_distil import TextBridge
        student = SimpleNamespace(pieces=["<pad>", "a", "<eos>"], eos_id=2)
        teacher = SimpleNamespace(get_vocab=lambda: {"<pad>":0, "a":1, "<eos>":2, "z":3},
                                  convert_tokens_to_ids=lambda token: 2)
        bridge = TextBridge(student, teacher, 4, "cpu")
        s, t = torch.zeros(1, 1, 3), torch.zeros(1, 1, 4)
        positions = torch.tensor([[0, 0, 0]])
        lifted = bridge.lift(s, t, positions, 1.)
        torch.testing.assert_close(lifted.softmax(-1)[0, 0], torch.tensor([.5, .25, .25]))
        torch.testing.assert_close(bridge.loss(s, t, positions, 1.),
                                   distillation_loss(s, lifted, torch.tensor([[1]]), 1.))

    def test_flash_and_v2_defaults(self):
        args = parse_args([])
        self.assertEqual((args.student_model, args.teacher_model), (STUDENT, TEACHER))
        self.assertAlmostEqual(parse_args(["--lambda", "0.2"]).loss_lambda, 0.2)
        self.assertTrue(parse_args(["--lora_enable", "True"]).lora_enable)
