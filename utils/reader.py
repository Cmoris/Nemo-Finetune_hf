import json
import os
import random
from typing import List

import soxr
import numpy as np
import soundfile
from torch.utils.data import Dataset
from tqdm import tqdm

def resolve_data_list_paths(data_list_path):
    """将文件、目录或它们的列表展开为文件列表；目录仅扫描当前层。"""
    if isinstance(data_list_path, (str, os.PathLike)):
        paths = [data_list_path]
    elif isinstance(data_list_path, (list, tuple)):
        paths = data_list_path
    else:
        raise TypeError("data_list_path必须为文件/目录路径或路径列表")

    resolved_paths = []
    for path in paths:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("data_list_path列表中的元素必须为文件/目录路径")
        path = os.fspath(path)
        if os.path.isdir(path):
            files = sorted(
                os.path.join(path, name) for name in os.listdir(path)
                if name.lower().endswith((".json", ".jsonl"))
                and os.path.isfile(os.path.join(path, name))
            )
            if not files:
                raise ValueError(f"数据目录中没有 JSON/JSONL 数据列表文件：{path}")
            resolved_paths.extend(files)
        else:
            resolved_paths.append(path)
    return resolved_paths


def load_data_list(data_list_path, min_duration, max_duration, min_sentence, max_sentence):
    """读取文件、目录或路径列表中的逐行 JSON 数据，合并并过滤。"""
    paths = resolve_data_list_paths(data_list_path)
    data_list = []
    for path in paths:
        if str(path).lower().endswith(".header"):
            from utils.binary import DatasetReader
            reader = DatasetReader(str(path), min_duration=min_duration, max_duration=max_duration)
            for key in reader.get_keys():
                item = reader.get_data(key)
                text = item.get("sentence") or "".join(s["text"] for s in item.get("sentences", []))
                if min_sentence <= len(text) <= max_sentence:
                    audio = item["audio"]
                    if not os.path.isabs(audio["path"]) and not os.path.isfile(audio["path"]):
                        audio["path"] = os.path.join(os.path.dirname(path), audio["path"])
                    data_list.append(item)
            reader.close()
            continue
        with open(path, 'r', encoding='utf-8-sig') as f:
            for line in tqdm(f, desc='读取数据列表'):
                if not line.strip():
                    continue
                line = json.loads(line)
                if not isinstance(line, dict):
                    continue
                if "audio_filepath" in line:
                    line["audio"] = {"path": line["audio_filepath"]}
                    if "offset" in line:
                        start = float(line["offset"])
                        line["audio"].update(start_time=start, end_time=start + line["duration"])
                    line["sentence"] = line.get("text", line.get("answer", line.get("sentence", "")))
                    if not line["sentence"].strip():
                        continue
                    if not line.get("language"):
                        line["language"] = line.get("source_lang") or line.get("target_lang")
                if line["duration"] < min_duration:
                    continue
                if max_duration != -1 and line["duration"] > max_duration:
                    continue
                if 'sentence' in line:
                    sentence_len = len(line["sentence"])
                else:
                    sentence_len = sum(len(s['text']) for s in line["sentences"])
                if sentence_len < min_sentence or sentence_len > max_sentence:
                    continue
                if "audio" not in line:
                    data_list.append(line)
                    continue
                audio = line["audio"]
                if not os.path.isabs(audio["path"]) and not os.path.isfile(audio["path"]):
                    audio["path"] = os.path.join(os.path.dirname(path), audio["path"])
                data_list.append(line)
    return data_list


class CustomDataset(Dataset):
    max_supported_duration = 30

    def __init__(self,
                 data_list_path,
                 mono=True,
                 language=None,
                 sample_rate=16000,
                 min_duration=0.5,
                 max_duration=30,
                 min_sentence=1,
                 max_sentence=200,
                 augment_config_path=None):
        """
        Args:
            data_list_path: 逐行 JSON/JSONL 文件、包含这些文件的目录，或文件/目录路径列表
            mono: 是否将音频转换成单通道，这个必须是True
            language: 微调数据的语言
            sample_rate: 音频的采样率，默认是16000
            min_duration: 小于这个时间段的音频将被截断，单位秒，不能小于0.5，默认0.5s
            max_duration: 大于这个时间段的音频将被截断，单位秒，不能大于30，默认30s
            min_sentence: 微调时最少的句子字数，默认1
            max_sentence: 微调时最多句子字数，默认200
            augment_config_path: 数据增强配置参数文件路径
        """
        super(CustomDataset, self).__init__()
        assert min_duration >= 0.5, f"min_duration不能小于0.5，当前为：{min_duration}"
        if self.max_supported_duration is not None:
            assert max_duration == -1 or min_duration <= max_duration <= self.max_supported_duration, f"max_duration不能大于{self.max_supported_duration}，当前为：{max_duration}"
        assert min_sentence >= 1, f"min_sentence不能小于1，当前为：{min_sentence}"
        if max_sentence < min_sentence:
            raise ValueError("max_sentence must be >= min_sentence")
        self.data_list_path = data_list_path
        self.sample_rate = sample_rate
        self.mono = mono
        self.language = language
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_sentence = min_sentence
        self.max_sentence = max_sentence
        self.data_list: List[dict] = []
        self._load_data_list()
        self.augment_configs = None
        self.noise_paths = None
        self.speed_rates = None
        if augment_config_path:
            with open(augment_config_path, 'r', encoding='utf-8-sig') as f:
                self.augment_configs = json.load(f)

    def _load_data_list(self):
        self.data_list = load_data_list(self.data_list_path, self.min_duration,
                                        self.max_duration, self.min_sentence, self.max_sentence)

    # 从数据列表里面获取音频数据、采样率和文本
    def _get_list_data(self, idx):
        data_list = self.data_list[idx]
        # 分割音频路径和标签
        audio_file = data_list["audio"]['path']
        if 'sentence' not in data_list:
            transcript = ' '.join(s['text'].strip() for s in data_list['sentences'])
        else:
            transcript = data_list["sentence"]
        language = data_list["language"] if 'language' in data_list.keys() else None
        if 'start_time' not in data_list["audio"].keys():
            sample, sample_rate = soundfile.read(audio_file, dtype='float32')
        else:
            start_time, end_time = data_list["audio"]["start_time"], data_list["audio"]["end_time"]
            # 分割读取音频
            sample, sample_rate = self.slice_from_file(audio_file, start=start_time, end=end_time)
        sample = sample.T
        # 转成单通道
        if self.mono:
            if sample.ndim > 1:
                sample = sample.mean(axis=0)
        # 数据增强
        if self.augment_configs:
            sample, sample_rate = self.augment(sample, sample_rate)
        # 重采样
        if self.sample_rate != sample_rate:
            sample = self.resample(sample, orig_sr=sample_rate, target_sr=self.sample_rate)
        return sample, self.sample_rate, transcript, language

    def __getitem__(self, idx):
        sample, _, text, language = self._get_list_data(idx)
        return sample, text, language or self.language

    def __len__(self):
        return len(self.data_list)

    @staticmethod
    def slice_from_file(file, start, end):
        sndfile = soundfile.SoundFile(file)
        sample_rate = sndfile.samplerate
        duration = round(float(len(sndfile)) / sample_rate, 3)
        start = round(start, 3)
        end = round(end, 3)
        # 从末尾开始计
        if start < 0.0: start += duration
        if end < 0.0: end += duration
        # 保证数据不越界
        if start < 0.0: start = 0.0
        if end > duration: end = duration
        if end < 0.0:
            raise ValueError("切片结束位置(%f s)越界" % end)
        if start > end:
            raise ValueError("切片开始位置(%f s)晚于切片结束位置(%f s)" % (start, end))
        start_frame = int(start * sample_rate)
        end_frame = int(end * sample_rate)
        sndfile.seek(start_frame)
        sample = sndfile.read(frames=end_frame - start_frame, dtype='float32')
        return sample, sample_rate

    # 数据增强
    def augment(self, sample, sample_rate):
        for config in self.augment_configs:
            if config['type'] == 'speed' and random.random() < config['prob']:
                if self.speed_rates is None:
                    min_speed_rate, max_speed_rate, num_rates = config['params']['min_speed_rate'], \
                        config['params']['max_speed_rate'], config['params']['num_rates']
                    self.speed_rates = np.linspace(min_speed_rate, max_speed_rate, num_rates, endpoint=True)
                rate = random.choice(self.speed_rates)
                sample = self.change_speed(sample, speed_rate=rate)
            if config['type'] == 'shift' and random.random() < config['prob']:
                min_shift_ms, max_shift_ms = config['params']['min_shift_ms'], config['params']['max_shift_ms']
                shift_ms = random.randint(min_shift_ms, max_shift_ms)
                sample = self.shift(sample, sample_rate, shift_ms=shift_ms)
            if config['type'] == 'volume' and random.random() < config['prob']:
                min_gain_dBFS, max_gain_dBFS = config['params']['min_gain_dBFS'], config['params']['max_gain_dBFS']
                gain = random.randint(min_gain_dBFS, max_gain_dBFS)
                sample = self.volume(sample, gain=gain)
            if config['type'] == 'resample' and random.random() < config['prob']:
                new_sample_rates = config['params']['new_sample_rates']
                new_sample_rate = np.random.choice(new_sample_rates)
                sample = self.resample(sample, orig_sr=sample_rate, target_sr=new_sample_rate)
                sample_rate = new_sample_rate
            if config['type'] == 'noise' and random.random() < config['prob']:
                min_snr_dB, max_snr_dB = config['params']['min_snr_dB'], config['params']['max_snr_dB']
                if self.noise_paths is None:
                    self.noise_paths = []
                    noise_dir = config["params"]["noise_dir"]
                    if os.path.exists(noise_dir):
                        for file in os.listdir(noise_dir):
                            self.noise_paths.append(os.path.join(noise_dir, file))
                if not self.noise_paths:
                    raise ValueError(f"No noise samples in {noise_dir}")
                noise_path = random.choice(self.noise_paths)
                snr_dB = random.randint(min_snr_dB, max_snr_dB)
                sample = self.add_noise(sample, sample_rate, noise_path=noise_path, snr_dB=snr_dB)
        return sample, sample_rate

    # 改变语速
    @staticmethod
    def change_speed(sample, speed_rate):
        if speed_rate == 1.0:
            return sample
        if speed_rate <= 0:
            raise ValueError("速度速率应大于零")
        old_length = sample.shape[0]
        new_length = int(old_length / speed_rate)
        old_indices = np.arange(old_length)
        new_indices = np.linspace(start=0, stop=old_length, num=new_length)
        sample = np.interp(new_indices, old_indices, sample).astype(np.float32)
        return sample

    # 音频偏移
    @staticmethod
    def shift(sample, sample_rate, shift_ms):
        duration = sample.shape[0] / sample_rate
        if abs(shift_ms) / 1000.0 > duration:
            raise ValueError("shift_ms的绝对值应该小于音频持续时间")
        shift_samples = int(shift_ms * sample_rate / 1000)
        if shift_samples > 0:
            sample[:-shift_samples] = sample[shift_samples:]
            sample[-shift_samples:] = 0
        elif shift_samples < 0:
            sample[-shift_samples:] = sample[:shift_samples]
            sample[:-shift_samples] = 0
        return sample

    # 改变音量
    @staticmethod
    def volume(sample, gain):
        sample *= 10.**(gain / 20.)
        return sample

    # 声音重采样
    @staticmethod
    def resample(sample, orig_sr, target_sr):
        sample = soxr.resample(sample, orig_sr, target_sr)
        return sample

    # 添加噪声
    def add_noise(self, sample, sample_rate, noise_path, snr_dB, max_gain_db=300.0):
        noise_sample, sr = soundfile.read(noise_path, dtype="float32")
        if noise_sample.ndim > 1:
            noise_sample = noise_sample.mean(axis=1)
        if sr != sample_rate:
            noise_sample = self.resample(noise_sample, sr, sample_rate)
        # 标准化音频音量，保证噪声不会太大
        target_db = -20
        gain = min(max_gain_db, target_db - self.rms_db(sample))
        sample *= 10. ** (gain / 20.)
        # 指定噪声音量
        sample_rms_db, noise_rms_db = self.rms_db(sample), self.rms_db(noise_sample)
        noise_gain_db = min(sample_rms_db - noise_rms_db - snr_dB, max_gain_db)
        noise_sample *= 10. ** (noise_gain_db / 20.)
        # 固定噪声长度
        if noise_sample.shape[0] < sample.shape[0]:
            diff_duration = sample.shape[0] - noise_sample.shape[0]
            noise_sample = np.pad(noise_sample, (0, diff_duration), 'wrap')
        elif noise_sample.shape[0] > sample.shape[0]:
            start_frame = random.randint(0, noise_sample.shape[0] - sample.shape[0])
            noise_sample = noise_sample[start_frame:sample.shape[0] + start_frame]
        sample += noise_sample
        return sample

    @staticmethod
    def rms_db(sample):
        mean_square = np.mean(sample ** 2)
        return 10 * np.log10(max(mean_square, 1e-12))
