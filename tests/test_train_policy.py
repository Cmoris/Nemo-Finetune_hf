import unittest

import torch
from train_policy import PolicyOnlyTrainer


class PolicyTest(unittest.TestCase):
    def test_rollback_on_late_failure(self):
        policy = torch.nn.Linear(1, 1)
        opt = torch.optim.AdamW(policy.parameters())
        before = policy.weight.detach().clone()
        rng = torch.get_rng_state()

        def fail(*args):
            policy(torch.rand(1, 1)).sum().backward()
            opt.step()
            raise RuntimeError("failed trial")

        trainer = object.__new__(PolicyOnlyTrainer)
        trainer.policy, trainer.policy_optimizer, trainer._lookahead = policy, opt, fail
        with self.assertRaisesRegex(RuntimeError, "failed trial"):
            PolicyOnlyTrainer.step(trainer, [], None)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(before, policy.weight))
        self.assertFalse(opt.state)
        self.assertIsNone(policy.weight.grad)
