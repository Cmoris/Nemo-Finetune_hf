import contextlib
import io
from unittest.mock import Mock
import unittest
import torch
from torch.nn import functional as F

from train_grpo_distill import corpus_wer, parse_args, strategy_grpo_loss


class StrategyTests(unittest.TestCase):
    def test_corpus_wer_is_word_weighted_and_handles_empty(self):
        # One error in five reference words, not a mean of sentence WERs (0.5).
        self.assertAlmostEqual(corpus_wer(["a b c d", "e"], ["A B C D!", "x"]), 0.2)
        self.assertEqual(corpus_wer([""], ["a b"]), 2.0)
        self.assertEqual(corpus_wer([""], [""]), 0.0)
        self.assertEqual(corpus_wer(["a"], [""]), 1.0)
        with self.assertRaises(ValueError):
            corpus_wer([], [])

    def test_grpo_favors_wer_reduction_not_increase(self):
        logits = torch.nn.Parameter(torch.zeros(3))
        actions = torch.tensor([0, 1, 2])
        old = F.log_softmax(logits.detach(), -1)[actions]
        # Action 0 improves WER, action 1 has no effect, action 2 makes it worse.
        rewards = torch.tensor([-0.2, 0.0, 0.2])
        loss = strategy_grpo_loss(logits, actions, old, rewards, old, beta=0, entropy_coef=0)
        loss.backward()
        self.assertLess(logits.grad[0].item(), 0)
        self.assertGreater(logits.grad[2].item(), 0)
        updated = (logits.detach() - 0.1 * logits.grad).softmax(-1)
        self.assertGreater(updated[0].item(), updated[2].item())

    def test_tied_rewards_and_exact_reference_kl(self):
        logits = torch.tensor([1.0, -1.0], requires_grad=True)
        actions = torch.tensor([0, 0])
        ref = torch.full((2,), -torch.log(torch.tensor(2.0)).item())
        logps = logits.log_softmax(-1)
        loss = strategy_grpo_loss(logits, actions, logps[actions].detach(),
                                  torch.zeros(2), ref, beta=0.4, entropy_coef=0)
        torch.testing.assert_close(loss, 0.4 * (logps.exp() * (logps - ref)).sum())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
