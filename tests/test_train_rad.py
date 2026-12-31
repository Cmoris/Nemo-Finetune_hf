import copy
import unittest
import math
import torch
from torch.nn import functional as F
from train_rad import (AdamWLookahead, RADTrainer, completion_mask, gradients,
                       opd_surrogate, parse_args, reward_objective,
                       temporary_parameters, token_alignment_scores, exact_match_reward)


class RADMathTests(unittest.TestCase):
    def test_rewards_groups_and_eos_mask(self):
        self.assertEqual(exact_match_reward("你好，世界！", "你好，世界！"), 1.)
        self.assertEqual(exact_match_reward("", ""), 1.)
        for ref, hyp in (("你好，世界！", "你好世界"), ("A cat.", "a cat."),
                         ("cat", " cat"), ("cat", "cat "), ("a b", "a  b"),
                         ("Ａ", "A"), ("é", "e\u0301"), ("", "abc"),
                         ("cat", "car"), ("cat", "totally wrong")):
            with self.subTest(ref=ref, hyp=hyp):
                self.assertEqual(exact_match_reward(ref, hyp), 0.)
        mask = completion_mask(torch.tensor([[2, 2, 2], [4, 2, 2], [4, 5, 6]]), 2, 2)
        torch.testing.assert_close(mask, torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool))
        logps = torch.randn(4, 3, requires_grad=True)
        objective = reward_objective(logps, torch.tensor([1., 1., 0., 0.]), torch.ones_like(logps, dtype=torch.bool), 2)
        objective.backward()
        torch.testing.assert_close(logps.grad, torch.zeros_like(logps))

    def test_binary_reward_gradient_matches_group_advantages(self):
        logps = torch.randn(2, 3, requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        reward_objective(logps, torch.tensor([1., 0.]), mask, 2).backward()
        advantage = 0.5 / (0.5 + 1e-4)
        expected = torch.tensor([[advantage / 4, advantage / 4, 0.],
                                 [-advantage / 6] * 3])
        torch.testing.assert_close(logps.grad, expected)

    def test_surrogate_has_plus_one_and_detached_teacher(self):
        logps = torch.tensor([[-2., -3.]], requires_grad=True)
        old = logps.detach().clone().requires_grad_()
        teacher = torch.tensor([[-1., -4.]], requires_grad=True)
        loss = opd_surrogate(logps, old, teacher).sum()
        loss.backward()
        torch.testing.assert_close(logps.grad, logps.detach() - teacher.detach() + 1)
        self.assertIsNone(old.grad)
        self.assertIsNone(teacher.grad)

    def test_detached_rollout_correction_clips_at_five(self):
        logps = torch.tensor([-1., -2., -3.], requires_grad=True)
        sampling = torch.tensor([-5., -2., -2.], requires_grad=True)
        losses = opd_surrogate(logps, logps.detach(), logps.detach() - 1, sampling)
        expected = torch.tensor([5., 1., math.exp(-1.)])
        torch.testing.assert_close(losses, expected)
        losses.sum().backward()
        torch.testing.assert_close(logps.grad, 2 * expected)
        self.assertIsNone(sampling.grad)

    def test_exact_jvp_matches_explicit_per_token_gradients(self):
        theta = torch.tensor([0.3, -0.4], dtype=torch.float64, requires_grad=True)
        direction = torch.tensor([0.7, -0.2], dtype=torch.float64)
        logps = torch.stack([theta.square().sum(), theta.prod(), theta.sin().sum()])
        losses = opd_surrogate(logps, logps.detach(), logps.detach() + 0.2)
        expected = torch.stack([-(torch.autograd.grad(x, theta, retain_graph=True)[0] * direction).sum()
                                for x in losses])
        scores = token_alignment_scores(losses, (theta,), (direction,))
        torch.testing.assert_close(scores, expected)
        self.assertIsNone(theta.grad)

    def test_adamw_step_and_vjp_match_finite_difference(self):
        for clipping in (0., 0.15):
            for initialized in (False, True):
                with self.subTest(clipping=clipping, initialized=initialized):
                    p = torch.nn.Parameter(torch.tensor([0.2, -0.7], dtype=torch.float64))
                    optimizer = torch.optim.AdamW([p], lr=0.03, weight_decay=0.04, eps=1e-5)
                    if initialized:
                        p.grad = torch.tensor([0.3, -0.2], dtype=p.dtype)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    start, state = p.detach().clone(), copy.deepcopy(optimizer.state_dict())
                    g = torch.tensor([0.5, -0.8], dtype=p.dtype)
                    reward_grad = torch.tensor([0.4, -0.6], dtype=p.dtype)
                    lookahead = AdamWLookahead(optimizer, (p,), (g,), clipping)

                    def true_step(gradient):
                        param = torch.nn.Parameter(start.clone())
                        opt = torch.optim.AdamW([param])
                        opt.load_state_dict(copy.deepcopy(state))
                        param.grad = gradient.clone()
                        if clipping:
                            torch.nn.utils.clip_grad_norm_([param], clipping)
                        opt.step()
                        return param.detach()

                    torch.testing.assert_close(lookahead.updated[0], true_step(g))
                    expected = torch.zeros_like(g)
                    for j in range(len(g)):
                        delta = torch.zeros_like(g)
                        delta[j] = 1e-5
                        expected[j] = -((true_step(g + delta) - true_step(g - delta)) * reward_grad).sum() / 2e-5
                    torch.testing.assert_close(lookahead.reward_direction((reward_grad,))[0], expected, atol=1e-8, rtol=1e-5)
                    torch.testing.assert_close(p, start)
                    self.assertIsNone(p.grad)
                    self.assertEqual(len(optimizer.state), len(state["state"]))
                    for value in optimizer.state.values():
                        for key, tensor in value.items():
                            torch.testing.assert_close(tensor, state["state"][0][key])

    def test_zero_weight_first_adam_step_is_finite(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.]))
        optimizer = torch.optim.AdamW([p], lr=1e-4, weight_decay=0.01)
        lookahead = AdamWLookahead(optimizer, (p,), (torch.zeros_like(p),), 1.)
        torch.testing.assert_close(lookahead.updated[0], p * (1 - 1e-6))
        torch.testing.assert_close(lookahead.reward_direction((torch.ones_like(p),))[0],
                                   torch.full_like(p, 1e-4 / optimizer.defaults["eps"]))
        self.assertFalse(optimizer.state)

    def test_projection_and_score_sign_increase_reward(self):
        # A teacher update towards theta=+1 helps reward J=theta.
        theta = torch.tensor(0., requires_grad=True)
        losses = ((theta - 1).square()).reshape(1)
        score = token_alignment_scores(losses, (theta,), (torch.tensor(1.),))
        self.assertGreater(score.item(), 0)
        weights = (0 + 1e4 * score).clamp(-1, 1).detach()
        final = (weights * (theta - 1).square()).sum()
        grad = gradients(final, (theta,))[0]
        self.assertGreater((theta - 0.1 * grad).item(), theta.item())

    def test_temporary_parameters_rollback_on_error(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.]))
        p.grad = torch.tensor([3., 4.])
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with temporary_parameters((p,), (torch.zeros_like(p),)):
                torch.testing.assert_close(p, torch.zeros_like(p))
                raise RuntimeError("intentional")
        torch.testing.assert_close(p, torch.tensor([1., 2.]))
        torch.testing.assert_close(p.grad, torch.tensor([3., 4.]))
