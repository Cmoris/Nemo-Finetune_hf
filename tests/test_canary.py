"""Offline regression checks using the cached Flash archive and tiny teacher tensors."""
import unittest
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from canary import CanaryConfig, FlashCanary, load_flash
from train_distil import TextBridge
from utils.canary_batch import CanaryCollator, common_positions


class TeacherTokenizer:
    def get_vocab(self):
        return {"<|endoftext|>": 0, "▁hello": 1, "▁world": 2}

    def convert_tokens_to_ids(self, token):
        return self.get_vocab()[token]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(["", "hello", "world"][i] for i in ids)


class CheckpointTests(unittest.TestCase):
    def test_projection_and_positions_survive_reload(self):
        config = CanaryConfig(
            vocab_size=32,
            encoder_config=dict(model_type="parakeet_encoder", num_mel_bins=128, num_hidden_layers=1,
                                hidden_size=32, intermediate_size=64, num_attention_heads=8,
                                subsampling_conv_channels=8),
            decoder_config=dict(vocab_size=32, hidden_size=64, intermediate_size=128,
                                num_hidden_layers=1, num_attention_heads=8),
        )
        model = FlashCanary(config).eval()
        batch = dict(input_features=torch.randn(1, 80, 128), attention_mask=torch.ones(1, 80, dtype=torch.long),
                     decoder_input_ids=torch.tensor([[7, 4, 16, 12]]))
        directory = Path(f".test-canary-{uuid4().hex}")
        directory.mkdir()
        self.addCleanup(rmtree, directory)
        with torch.no_grad():
            model.save_pretrained(directory)
            restored = FlashCanary.from_pretrained(directory).eval()
            torch.testing.assert_close(model(**batch).logits, restored(**batch).logits)


class CanaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.model, cls.tokenizer = load_flash(local_files_only=True)
        except LocalEntryNotFoundError as exc:
            raise unittest.SkipTest("需要缓存学生 .nemo 文件") from exc

    def test_labels_and_loss(self):
        samples = [(np.ones(11000, np.float32), "Hello world.", "English"),
                   (np.zeros(9000, np.float32), "Ja", "de")]
        batch = CanaryCollator(self.tokenizer)(samples)
        for i, (_, text, _) in enumerate(samples):
            code = ["en", "de"][i]
            prompt = self.tokenizer.prompt(code)
            answer = self.tokenizer.encode(text, code)
            self.assertEqual(self.tokenizer.decode(answer, code), text)
            self.assertEqual(batch["decoder_input_ids"][i, :len(prompt)].tolist(), prompt)
            labels = batch["labels"][i]
            self.assertEqual(labels[labels != -100].tolist(), answer + [self.tokenizer.eos_id])
            self.assertEqual(labels[len(prompt) - 1].item(), answer[0])
        self.model.eval()
        with torch.no_grad():
            output = self.model(**batch, use_cache=False)
        expected = torch.nn.functional.cross_entropy(output.logits.flatten(0, 1), batch["labels"].flatten())
        torch.testing.assert_close(output.loss, expected)

    def test_cross_vocab(self):
        teacher = TeacherTokenizer()
        ids = self.tokenizer.encode("hello world", "en")
        positions = list(common_positions(self.tokenizer, teacher, "en", ids, [1, 2]))
        self.assertEqual(positions[0], (0, 0))
        self.assertEqual(positions[-1], (len(ids), 2))
        bridge = TextBridge(self.tokenizer, teacher, 3, "cpu")
        student_logits = torch.randn(1, len(ids) + 1, len(self.tokenizer.pieces), requires_grad=True)
        teacher_logits = torch.randn(1, 3, 3)
        indices = torch.tensor([(0, s, t) for s, t in positions])
        loss = bridge.loss(student_logits, teacher_logits, indices, 1.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(student_logits.grad.norm().item(), 0)
        unmatched = [i for i in range(len(ids)) if i not in dict(positions)]
        self.assertEqual(student_logits.grad[0, unmatched].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
