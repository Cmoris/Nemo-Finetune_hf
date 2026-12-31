import contextlib
import io
from pathlib import Path
from tests.paths import TemporaryDirectory
import unittest
import torch
from torch.distributions import Beta, kl_divergence
from torch.nn import functional as F
from transformers import set_seed
from model.qformer_policy import DecoderQFormerPolicy, QFormerPolicyConfig
from train_distil import distillation_loss
from train_grpo_distill_v2 import build_policy, parse_args, token_distillation_loss, token_grpo_loss


class QFormerDistillationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        set_seed(42)

    def args(self, *extra):
        return parse_args([
            "--reward_data", "dataset/reward.json", "--device", "cpu",
            "--qformer_hidden_size", "8", "--qformer_heads", "2",
            "--qformer_layers", "1", "--qformer_ffn_dim", "16",
            "--num_generations", "3", "--policy_learning_rate", "0.001", *extra,
        ])

    def trainer(self):
        from types import SimpleNamespace
        from train_grpo_distill_v2 import build_policy
        def cfg(dim):
            return SimpleNamespace(decoder_config=SimpleNamespace(hidden_size=dim, max_position_embeddings=8))
        return SimpleNamespace(policy=build_policy(self.args("--max_tokens", "8"), cfg(8), cfg(12)),
                               student=SimpleNamespace(config=cfg(8)), teacher=SimpleNamespace(config=cfg(12)))

    def batch(self):
        return dict(labels=torch.tensor([[3, 2, -100], [4, 5, 2]]))

    def assert_state(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            torch.testing.assert_close(left[key], right[key])

    def test_cli_validation(self):
        self.assertEqual(self.args("--max_token", "8").max_tokens, 8)
        for invalid in (
            ["--num_generations", "1"], ["--max_tokens", "0"], ["--inner_steps", "0"],
            ["--qformer_heads", "3"], ["--sampling_temperature", "nan"],
            ["--student_dropout", "1"], ["--beta", "nan"],
            ["--train_data", "dataset/reward.json"],
            ["--train_data", "dataset", "--reward_data", "dataset/reward.json"],
            ["--qformer_model", "policy.pt", "--resume_from_checkpoint", "checkpoint"],
        ):
            with self.subTest(invalid=invalid), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.args(*invalid)

    def test_initial_policy_mean_concentration_and_exploration(self):
        policy = self.trainer().policy.eval()
        mask = torch.ones(2, 3, dtype=torch.bool)
        for temperature in (0.5, 1.0, 2.0):
            for scale in (1.0, 10.0):
                distribution = policy(torch.randn(2, 3, 8) * scale,
                                      torch.randn(2, 3, 12) * scale, mask, temperature)
                torch.testing.assert_close(distribution.mean, torch.full((2, 3), 0.5), atol=0, rtol=0)
                expected = torch.full((2, 3), 1 + 19 / temperature)
                torch.testing.assert_close(distribution.concentration1, expected)
                torch.testing.assert_close(distribution.concentration0, expected)
                samples = distribution.sample((1000,))
                self.assertTrue(((samples > 0) & (samples < 1)).all())
                self.assertGreater(samples.std().item(), 0)
        distribution = policy(torch.randn(2, 3, 8), torch.randn(2, 3, 12), mask)
        torch.testing.assert_close(distribution.variance, torch.full((2, 3), 1 / 164))

    def test_projection_concat_queries_and_gradient_boundary(self):
        policy = self.trainer().policy
        student = torch.randn(2, 3, 8, requires_grad=True)
        teacher = torch.randn(2, 3, 12, requires_grad=True)
        mask = torch.ones(2, 3, dtype=torch.bool)
        memories, queries = [], []
        handles = [
            policy.memory_projection.register_forward_pre_hook(lambda _, inputs: memories.append(inputs[0])),
            policy.qformer.register_forward_pre_hook(lambda _, inputs: queries.append(inputs[0])),
        ]
        distribution = policy(student, teacher, mask)
        for handle in handles:
            handle.remove()
        self.assertEqual(memories[0].shape, (2, 3, 24))
        torch.testing.assert_close(memories[0][..., :12], teacher)
        torch.testing.assert_close(memories[0][..., 12:], policy.student_projection(student))
        self.assertEqual(queries[0].shape, (2, 8, 8))
        self.assertEqual(distribution.mean.shape, (2, 3))
        actions = torch.linspace(0.15, 0.85, 6).reshape(2, 3)
        loss = -distribution.log_prob(actions).mean()
        loss.backward()
        self.assertIsNone(student.grad)
        self.assertIsNone(teacher.grad)
        upstream = (policy.student_projection.weight, policy.memory_projection.weight,
                    policy.queries, policy.qformer.layers[0].multihead_attn.in_proj_weight)
        for parameter in upstream:
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.abs().sum().item(), 0)
        self.assertGreater(policy.policy_head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(policy.policy_head.bias.grad.abs().sum().item(), 0)
        torch.optim.SGD(policy.parameters(), lr=0.01).step()
        policy.zero_grad(set_to_none=True)
        # After the initial head update, gradients reach the full policy only.
        loss = -policy(student, teacher, mask).log_prob(actions).mean()
        loss.backward()
        self.assertIsNone(student.grad)
        self.assertIsNone(teacher.grad)
        for parameter in (policy.student_projection.weight, policy.memory_projection.weight,
                          policy.queries, policy.policy_head.weight,
                          policy.qformer.layers[0].multihead_attn.in_proj_weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        identity = DecoderQFormerPolicy(QFormerPolicyConfig(8, 8, 8, 8, 1, 2, 16))
        self.assertIsInstance(identity.student_projection, torch.nn.Identity)

    def test_padding_invariance_and_length_errors(self):
        policy = self.trainer().policy.eval()
        # Test a nonconstant policy; zero-initialized head would hide mask bugs.
        with torch.no_grad():
            policy.policy_head.weight.normal_(std=0.1)
        student, teacher = torch.randn(2, 3, 8), torch.randn(2, 3, 12)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        with torch.no_grad():
            expected = policy(student, teacher, mask).mean
            changed_student, changed_teacher = student.clone(), teacher.clone()
            changed_student[~mask] = 1e6
            changed_teacher[~mask] = -1e6
            actual = policy(changed_student, changed_teacher, mask).mean
            torch.testing.assert_close(actual[mask], expected[mask])
            padded = policy(
                F.pad(student, (0, 0, 0, 2)), F.pad(teacher, (0, 0, 0, 2)),
                F.pad(mask, (0, 2), value=False)).mean[:, :3]
            torch.testing.assert_close(padded[mask], expected[mask])
        with self.assertRaises(ValueError):
            policy(torch.zeros(1, 9, 8), torch.zeros(1, 9, 12), torch.ones(1, 9, dtype=torch.bool))
        with self.assertRaises(ValueError):
            policy(student, teacher, torch.zeros_like(mask))

    def test_policy_file_and_directory_roundtrip(self):
        trainer = self.trainer()
        policy = trainer.policy.eval()
        # Simulate a trained/legacy head: loading must not reset it to 0.5.
        with torch.no_grad():
            policy.policy_head.weight.normal_(std=0.1)
            policy.policy_head.bias.copy_(torch.tensor([2.0, 5.0]))
        contexts = [dict(student_hidden=torch.randn(2, 3, 8), teacher_hidden=torch.randn(2, 3, 12),
                         mask=self.batch()["labels"].ne(-100))]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.pt"
            policy.save_pretrained(path)
            restored = DecoderQFormerPolicy.from_pretrained(path).eval()
            self.assert_state(policy.state_dict(), restored.state_dict())
            torch.testing.assert_close(policy(**contexts[0]).mean, restored(**contexts[0]).mean)
            policy.save_pretrained(directory)
            args = self.args("--qformer_model", directory)
            loaded = build_policy(args, trainer.student.config, trainer.teacher.config)
            self.assert_state(loaded.state_dict(), policy.state_dict())
            self.assertEqual(args.max_tokens, 8)
            args.max_tokens = 7
            with self.assertRaises(ValueError):
                build_policy(args, trainer.student.config, trainer.teacher.config)
            args.max_tokens = 8
            with self.assertRaises(ValueError):
                build_policy(args, trainer.teacher.config, trainer.teacher.config)

    def test_token_kd_extremes_mask_and_detachment(self):
        labels = self.batch()["labels"]
        student = torch.randn(2, 3, 16, requires_grad=True)
        teacher = torch.randn(2, 3, 16, requires_grad=True)
        ce = F.cross_entropy(student.reshape(-1, 16), labels.reshape(-1), ignore_index=-100)
        kd = distillation_loss(student, teacher, labels, 2.0)
        for strength in (0.0, 0.25, 1.0):
            weights = torch.full(labels.shape, strength, requires_grad=True)
            actual = token_distillation_loss(student, teacher, labels, weights, 2.0)
            torch.testing.assert_close(actual, (1 - strength) * ce + strength * kd)
            actual.backward(retain_graph=True)
            self.assertIsNone(weights.grad)
        self.assertIsNone(teacher.grad)
        self.assertEqual(student.grad[labels.eq(-100)].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            token_distillation_loss(student, teacher, labels, torch.full(labels.shape, 1.1), 2.0)
        with self.assertRaises(ValueError):
            token_distillation_loss(student, teacher, torch.full_like(labels, -100),
                                    torch.zeros_like(labels), 2.0)

    def test_grpo_favors_lower_wer_and_ignores_padding(self):
        alpha = torch.tensor([[2.0, 2.0]], requires_grad=True)
        distribution = Beta(alpha, torch.full_like(alpha, 2.0))
        actions = torch.tensor([[[0.2, 0.3]], [[0.8, 0.7]]])
        mask = torch.tensor([[True, False]])
        loss = token_grpo_loss(distribution, actions, distribution.log_prob(actions).detach(),
                               torch.tensor([0.2, -0.2]), Beta(torch.ones_like(alpha),
                               torch.ones_like(alpha)), mask, beta=0, entropy_coef=0)
        loss.backward()
        self.assertLess(alpha.grad[0, 0].item(), 0)  # Increasing alpha favors w=0.8.
        self.assertEqual(alpha.grad[0, 1].item(), 0)

    def test_tied_rewards_exact_beta_kl_and_entropy(self):
        alpha = torch.tensor([[2.0, 3.0]], requires_grad=True)
        distribution = Beta(alpha, torch.full_like(alpha, 2.0))
        reference = Beta(torch.ones_like(alpha), torch.ones_like(alpha))
        mask = torch.tensor([[True, False]])
        actions = torch.full((3, 1, 2), 0.4)
        loss = token_grpo_loss(distribution, actions, distribution.log_prob(actions).detach(),
                               torch.zeros(3), reference, mask, beta=0.4, entropy_coef=0.1)
        expected = (0.4 * kl_divergence(distribution, reference)[mask].mean()
                    - 0.1 * distribution.entropy()[mask].mean())
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(alpha.grad).all())
