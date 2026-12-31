import unittest
from pathlib import Path

import numpy as np
import torch
from tests.mini_canary import create_pair
from tests.paths import TemporaryDirectory
from utils.asr_processor import ASRProcessor


class ASRProcessorTest(unittest.TestCase):
    def test_padding_prompt_and_reload(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            create_pair(root)
            processor = ASRProcessor.from_pretrained(root / "student")
            waves = [np.zeros(n, dtype=np.float32) for n in (16000, 8000)]
            batch = processor(waves)
            self.assertEqual(batch.input_features.shape[1], 128)
            self.assertGreater(*batch.attention_mask.sum(1).tolist())
            sample = processor(waves[0], text="Hi there.")
            length = len(processor.tokenizer.prompt("en"))
            self.assertTrue(sample.labels[0, :length-1].eq(-100).all())
            self.assertEqual(sample.labels[0, -1], processor.tokenizer.eos_id)
            processor.save_pretrained(root / "copy")
            restored = ASRProcessor.from_pretrained(root / "copy")
            torch.testing.assert_close(batch.input_features, restored(waves).input_features)
            from tests.inspect_canary_padding import inspect
            records = inspect([(wave, "Hi", "en") for wave in waves], processor.tokenizer, root)
            self.assertGreater(records[1]["padded_frames"], records[0]["padded_frames"])
