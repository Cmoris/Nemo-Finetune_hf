import re
from typing import List, Any
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class Audio:
    signal: torch.Tensor
    lengths: torch.Tensor
    texts: list[str]
    languages: list[str]

    @classmethod
    def batch(cls, samples, device):
        waves, texts, languages = zip(*samples)
        waves = [torch.as_tensor(w, dtype=torch.float32) for w in waves]
        if any(not len(w) for w in waves) or any(not t.strip() for t in texts):
            raise ValueError("音频和参考文本不能为空")
        return cls(pad_sequence(waves, batch_first=True).to(device),
                   torch.tensor(list(map(len, waves)), device=device),
                   [t.strip() for t in texts], list(languages))


def remove_punctuation(text: str or List[str]):
    punctuation = '!,.;:?、！，。；：？'
    if isinstance(text, str):
        text = re.sub(r'[{}]+'.format(punctuation), '', text).strip()
        return text
    elif isinstance(text, list):
        result_text = []
        for t in text:
            t = re.sub(r'[{}]+'.format(punctuation), '', t).strip()
            result_text.append(t)
        return result_text
    else:
        raise Exception(f'不支持该类型{type(text)}')




@dataclass
class TransformerCollator:
    processor: object
    max_source_positions: int
    max_target_positions: int

    def __call__(self, features):
        batch_size = len(features)
        mel_bins = features[0]["input_features"].shape[0]
        max_frames = max(x["input_features"].shape[-1] for x in features)

        if max_frames > 4 * self.max_source_positions:
            raise ValueError(
                f"输入 {max_frames} 帧超过模型上限 "
                f"{4 * self.max_source_positions}"
            )

        input_features = torch.zeros(
            batch_size, mel_bins, max_frames, dtype=torch.float32
        )
        attention_mask = torch.zeros(
            batch_size, max_frames, dtype=torch.long
        )

        for i, item in enumerate(features):
            frames = item["input_features"].shape[-1]
            input_features[i, :, :frames] = item["input_features"]
            attention_mask[i, :frames] = 1

            length = len(item["labels"])
            if not 0 < length <= self.max_target_positions:
                raise ValueError(
                    f"标签 token 长度 {length} 不在 "
                    f"[1, {self.max_target_positions}] 内；"
                    "请切分样本或增大 max_target_positions"
                )

        labels = pad_sequence([torch.as_tensor(item["labels"], dtype=torch.long) for item in features],
                              batch_first=True, padding_value=-100)
        return {
            "input_features": input_features,
            "attention_mask": attention_mask,
            "labels": labels,
        }
