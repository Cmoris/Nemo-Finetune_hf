"""Canary feature extraction and language-aware processing for the scratch path."""
from pathlib import Path

import torch
from transformers import ParakeetFeatureExtractor

from canary import STUDENT, load_tokenizer
from utils.canary_batch import language_code


class LogMelFeatureExtractor(ParakeetFeatureExtractor):
    """Flash log-mel features. Return channels first for the standalone ASR Transformer."""
    def __init__(self, feature_size=128, sampling_rate=16000, n_fft=512, hop_length=160, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, n_fft=n_fft,
                         hop_length=hop_length, **kwargs)

    def __call__(self, audio, sampling_rate=16000, return_tensors="pt", **kwargs):
        kwargs.setdefault("padding", True)
        features = super().__call__(audio, sampling_rate=sampling_rate, return_tensors=return_tensors, **kwargs)
        features["input_features"] = features.input_features.transpose(1, 2).contiguous()
        return features


class ASRProcessor:
    model_input_names = ["input_features", "attention_mask", "decoder_input_ids"]

    def __init__(self, feature_extractor, tokenizer):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer

    def __call__(self, audio, sampling_rate=16000, text=None, language="en", punctuation=True, return_tensors="pt"):
        batch = self.feature_extractor(audio, sampling_rate=sampling_rate, return_tensors=return_tensors)
        if text is None:
            return batch
        lang = language_code(language)
        prompt = self.tokenizer.prompt(lang, punctuation)
        ids = self.tokenizer.encode(text.strip(), lang)
        batch["decoder_input_ids"] = torch.tensor([prompt + ids])
        batch["labels"] = torch.tensor([[-100] * (len(prompt) - 1) + ids + [self.tokenizer.eos_id]])
        return batch

    def decode(self, ids, language="en"):
        return self.tokenizer.decode(list(map(int, ids)), language_code(language))

    def batch_decode(self, rows, language="en"):
        return [self.decode(row, language) for row in rows]

    def save_pretrained(self, save_directory, **kwargs):
        self.tokenizer.save_pretrained(save_directory)
        self.feature_extractor.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, path=STUDENT, local_files_only=False):
        features = (LogMelFeatureExtractor.from_pretrained(path) if (Path(path) / "preprocessor_config.json").is_file()
                    else LogMelFeatureExtractor())
        return cls(features, load_tokenizer(path, local_files_only))
