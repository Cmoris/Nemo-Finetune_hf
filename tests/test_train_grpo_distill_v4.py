import unittest
import torch
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence

from model.qformer_policy_single import DecoderQFormerPolicy, QFormerPolicyConfig
from train_grpo_distill_v4 import token_distillation_loss, token_grpo_loss


class SentencePolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def policy(self):
        return DecoderQFormerPolicy(QFormerPolicyConfig(4, 6, 8, 8, 1, 2, 16))

    def test_conv_shapes_init_and_partial_batches(self):
        policy = self.policy()
        for batch, length in ((2, 3), (1, 8), (3, 1)):
            distribution = policy(torch.randn(batch, length, 4),
                                  torch.randn(batch, length, 6),
                                  torch.ones(batch, length, dtype=torch.bool))
            self.assertEqual(distribution.batch_shape, (batch, 1))
            self.assertEqual(distribution.sample((6,)).shape, (6, batch, 1))
            torch.testing.assert_close(distribution.concentration1,
                                       torch.full((batch, 1), 20.0))
            torch.testing.assert_close(distribution.mean, torch.full((batch, 1), 0.5))

    def test_padding_and_other_examples_do_not_change_sentence_distribution(self):
        policy = self.policy().eval()
        # A nonzero head is necessary: the zero-initialized head hides pooling bugs.
        torch.nn.init.normal_(policy.policy_head.weight, std=0.1)
        student, teacher = torch.randn(1, 2, 4), torch.randn(1, 2, 6)
        original = policy(student, teacher, torch.ones(1, 2, dtype=torch.bool))
        padded_student = torch.cat((student, torch.randn(1, 3, 4) * 100), dim=1)
        padded_teacher = torch.cat((teacher, torch.randn(1, 3, 6) * 100), dim=1)
        mask = torch.tensor([[True, True, False, False, False]])
        padded = policy(padded_student, padded_teacher, mask)
        combined = policy(torch.cat((padded_student, torch.randn(1, 5, 4))),
                          torch.cat((padded_teacher, torch.randn(1, 5, 6))),
                          torch.cat((mask, torch.ones(1, 5, dtype=torch.bool))))
        for name in ("concentration1", "concentration0"):
            torch.testing.assert_close(getattr(original, name), getattr(padded, name))
            torch.testing.assert_close(getattr(original, name), getattr(combined, name)[:1])

    def test_pooling_gradients_reach_policy_but_not_asr_features(self):
        policy = self.policy()
        student = torch.randn(2, 3, 4, requires_grad=True)
        teacher = torch.randn(2, 3, 6, requires_grad=True)
        mask = torch.ones(2, 3, dtype=torch.bool)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            distribution = policy(student, teacher, mask)
            loss = -distribution.log_prob(torch.tensor([[0.2], [0.3]])).mean()
            loss.backward()
            optimizer.step()
        self.assertIsNone(student.grad)
        self.assertIsNone(teacher.grad)
        for parameter in (policy.downsample_head.weight, policy.student_projection.weight,
                          policy.memory_projection.weight, policy.queries):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_sentence_loss_broadcast_and_detachment(self):
        labels = torch.tensor([[3, 2, -100], [4, 5, 2]])
        student = torch.randn(2, 3, 8, requires_grad=True)
        teacher = torch.randn(2, 3, 8, requires_grad=True)
        weights = torch.tensor([[0.2], [0.8]], requires_grad=True)
        mask = labels.ne(-100)
        ce = F.cross_entropy(student[mask], labels[mask], reduction="none")
        kd = F.kl_div(F.log_softmax(student[mask] / 1.5, dim=-1),
                      F.softmax(teacher[mask].detach() / 1.5, dim=-1),
                      reduction="none").sum(-1) * 1.5 ** 2
        expanded = weights.detach().expand_as(labels)[mask]
        loss = token_distillation_loss(student, teacher, labels, weights, 1.5)
        torch.testing.assert_close(loss, ((1 - expanded) * ce + expanded * kd).mean())
        loss.backward()
        self.assertIsNone(weights.grad)
        self.assertIsNone(teacher.grad)
        self.assertEqual(student.grad[~mask].abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, "batch,1"):
            token_distillation_loss(student, teacher, labels, torch.ones(2, 3), 1.5)

    def test_grpo_counts_each_sentence_once_not_per_token(self):
        distribution = Beta(torch.tensor([[3.0], [5.0]]), torch.tensor([[4.0], [2.0]]))
        reference = Beta(torch.full((2, 1), 4.0), torch.full((2, 1), 4.0))
        actions = torch.tensor([[[0.3], [0.6]], [[0.7], [0.8]]])
        old = distribution.log_prob(actions) + torch.tensor([[[0.1]], [[-0.1]]])
        rewards = torch.tensor([-0.01, 0.02])
        mask = torch.tensor([[True, False, False], [True, True, True]])
        actual = token_grpo_loss(distribution, actions, old, rewards, reference, mask)
        advantages = (rewards.mean() - rewards) / (rewards.std(unbiased=False) + 1e-4)
        ratio = (distribution.log_prob(actions) - old).exp()
        expected = -torch.minimum(ratio * advantages[:, None, None],
                                   ratio.clamp(0.8, 1.2) * advantages[:, None, None]).mean()
        expected += 0.04 * kl_divergence(distribution, reference).mean()
        expected -= 0.01 * distribution.entropy().mean()
        torch.testing.assert_close(actual, expected)
        longer = torch.ones(2, 7, dtype=torch.bool)
        torch.testing.assert_close(actual, token_grpo_loss(
            distribution, actions, old, rewards, reference, longer))
