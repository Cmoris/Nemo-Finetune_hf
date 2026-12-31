"""Exercise actual training entry points on offline, asymmetric Canary fixtures."""
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

from tests.paths import TemporaryDirectory
from tests.mini_canary import create_pair


class TrainingEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        torch.set_num_threads(1)
        create_pair(cls.root)

    def run_entry(self, name, *, policy=False, teacher=True, options=()):
        folder = self.root / name
        common = ["--student_model", str(self.root / "student"), "--local_files_only", "True",
                  "--train_data", str(self.root / "train.jsonl"), "--test_data", str(self.root / "test.jsonl"),
                  "--output_dir", str(folder), "--per_device_train_batch_size", "2",
                  "--per_device_eval_batch_size", "2", "--eval_steps", "1", "--save_steps", "1"]
        if teacher:
            common += ["--teacher_model", str(self.root / "teacher")]
        if policy:
            common += ["--reward_data", str(self.root / "reward.jsonl"), "--num_iterations", "1",
                       "--num_generations", "2", "--max_new_tokens", "2", "--qformer_hidden_size", "16",
                       "--qformer_heads", "2", "--qformer_layers", "1", "--qformer_ffn_dim", "32",
                       "--num_workers", "0", "--policy_update_steps", "1", "--device", "cpu"]
        else:
            common += ["--warmup_steps", "0", "--max_steps", "1", "--logging_steps", "1"]
        path = Path(__file__).resolve().parents[1] / (name + ".py")
        with patch.object(sys, "argv", [str(path), *common, *options]):
            runpy.run_path(str(path), run_name="__main__")
        checkpoint = folder / "checkpoint-final"
        if name == "train_policy":
            self.assertEqual({p.name for p in checkpoint.iterdir()}, {"qformer_policy.pt"})
        else:
            self.assertTrue((checkpoint / "languages.json").is_file())
            self.assertTrue(any(checkpoint.glob("*.safetensors")))
        return folder

    def test_supervised_and_grpo(self):
        self.run_entry("train", teacher=False)
        self.run_entry("finetune", teacher=False, options=["--lora_enable", "True"])
        self.run_entry("train_grpo", teacher=False, options=["--num_generations", "2", "--max_new_tokens", "3"])

    def test_distillation(self):
        for name in ("train_distil", "train_ada_kd", "train_encoder_distil", "train_onpolicy_distil",
                     "train_mixed_distil", "train_rad"):
            with self.subTest(entry=name):
                opts = ["--max_new_tokens", "3"] if name in ("train_mixed_distil","train_onpolicy_distil","train_rad") else []
                if name == "train_rad":
                    opts.extend(["--rad_variant", "simple", "--num_generations", "2"])
                folder = self.run_entry(name, options=opts)
                state = json.loads((folder / "checkpoint-1" / "trainer_state.json").read_text(encoding="utf8"))
                self.assertEqual(state["global_step"], 1)
                self.assertTrue(any("eval_loss" in entry for entry in state["log_history"]))

    def test_counterfactual_policies(self):
        for suffix in ("", "_beta", "_beta_kappa"):
            with self.subTest(version=suffix):
                options = ["--reward_holdout", "1", "--reward_batch_size", "1", "--reward_num_workers", "0",
                           "--reward_metric", "ce", "--actions", "0,0.5,1"]
                if suffix:
                    options.extend(["--policy_mode", "sample", "--advantage", "group", "--num_sampled_actions", "2"])
                self.run_entry("train_counterfactual_kd" + suffix, options=options)

    def test_lookahead_variants(self):
        for name in ("train_grpo_distill", "train_grpo_distill_v2", "train_grpo_distill_v3",
                     "train_grpo_distill_v3_2", "train_grpo_distill_v3_3", "train_grpo_distill_v3_4",
                     "train_grpo_distill_v3_5", "train_grpo_distill_v3_encoder",
                     "train_grpo_distill_v4", "train_policy"):
            with self.subTest(entry=name):
                self.run_entry(name, policy=True)
        folder = self.root / "train_grpo_distill_v3"
        self.run_entry(folder.name, policy=True, options=[
            "--resume_from_checkpoint", str(folder / "checkpoint-1"), "--num_iterations", "2"])
        metrics = (folder / "qformer_metrics.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual(json.loads(metrics[-1])["iteration"], 2)
