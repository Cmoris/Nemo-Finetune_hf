import unittest

import torch
from train_grpo import completion_mask, grpo_loss, normalize_text, transcript_reward, edit_distance, parse_args


class GRPOTests(unittest.TestCase):
    def test_rewards(self):
        reward = transcript_reward
        self.assertEqual(reward("你好，世界！", "你好世界"), 0)
        self.assertEqual(reward("你好", "你"), -0.5)
        self.assertEqual(reward("a b", "a c d", "wer"), -1)
        self.assertEqual(reward("", "abc"), -3)
        self.assertEqual(reward("Ａ B", "a b"), 0)

    def test_shared_eos_pad(self):
        mask = completion_mask(torch.tensor([[4, 2, 2, 2], [4, 5, 6, 7]]), 2, 2)
        self.assertEqual(mask.tolist(), [[True, True, False, False], [True] * 4])
        mask = completion_mask(torch.tensor([[2, 0, 0]]), 2, 0)
        self.assertEqual(mask.tolist(), [[True, False, False]])

    def test_advantage_gradient_and_padding(self):
        for loss_type in ("grpo", "cispo"):
            logps = torch.full((4, 3), -2.0, requires_grad=True)
            mask = torch.tensor([[True, True, False]] * 4)
            loss, kl = grpo_loss(
                logps, logps.detach(), logps.detach(), torch.tensor([0., -1., 2., 2.]),
                mask, 2, loss_type=loss_type)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(kl.item(), 0)
            loss.backward()
            self.assertLess(logps.grad[0, 0].item(), 0)
            self.assertGreater(logps.grad[1, 0].item(), 0)
            self.assertEqual(logps.grad[:, 2].abs().sum().item(), 0)
            self.assertEqual(logps.grad[2:].abs().sum().item(), 0)

    def test_kl_and_clipping(self):
        logps = torch.tensor([[-1.], [-3.]], requires_grad=True)
        old = torch.full_like(logps, -2.)
        ref = torch.full_like(logps, -2.)
        loss, kl = grpo_loss(
            logps, old, ref, torch.tensor([1., 0.]), torch.ones_like(logps, dtype=torch.bool), 2)
        self.assertGreater(kl.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(logps.grad).all())
