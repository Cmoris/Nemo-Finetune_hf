r"""用 Canary 筛选 WER 严格高于阈值的样本，输出训练可读的逐行 JSON。

在项目根目录运行，例如：
	python utils/data_filter.py --model_path nvidia/canary-180m-flash \
		--input_data dataset/trainset/LibriSpeech \
		--output_data dataset/trainset/LibriSpeech_hard/train.json \
		--wer_threshold 0.3 --language en --batch_size 4

WER 为比例（0.3 表示 30%，可能超过 1），不是 CER。中文需先分词。
忽略大小写和标点；空参考的 WER 定义为识别词数。只写清单，不复制音频。
仅处理指定时长范围内的音频，最长 30 秒，避免静默截断长音频后计算错误 WER。
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
	parser = argparse.ArgumentParser(description=__doc__,
									 formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--input_data", nargs="+", required=True,
						help="一个或多个 JSON/JSONL 文件或目录（只扫描目录当前层）")
	parser.add_argument("--output_data", required=True, help="输出 JSONL 清单，可使用 .json 后缀")
	parser.add_argument("--model_path", default="nvidia/canary-180m-flash")
	parser.add_argument("--processor_path", help="模型目录缺少 processor 时指定原始模型")
	parser.add_argument("--adapter_path", help="可选 LoRA 目录；model_path 指定基础模型")
	parser.add_argument("--wer_threshold", type=float, default=0.3)
	parser.add_argument("--language", default="en", help="整份数据统一的识别语言，如 en/fr")
	parser.add_argument("--batch_size", type=int, default=4)
	parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
	parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
	parser.add_argument("--max_new_tokens", type=int, default=440)
	parser.add_argument("--num_beams", type=int, default=1)
	parser.add_argument("--min_audio_len", type=float, default=0.5)
	parser.add_argument("--max_audio_len", type=float, default=30.0)
	parser.add_argument("--local_files_only", action="store_true")
	parser.add_argument("--overwrite", action="store_true", help="允许替换已有输出；仍禁止覆盖输入")
	args = parser.parse_args(argv)
	if not math.isfinite(args.wer_threshold) or args.wer_threshold < 0:
		parser.error("wer_threshold 必须是有限非负数，0.3 表示 30%")
	for name in ("batch_size", "max_new_tokens", "num_beams"):
		if getattr(args, name) < 1:
			parser.error(f"{name} 必须为正整数")
	if not 0 < args.min_audio_len <= args.max_audio_len <= 30:
		parser.error("需要 0 < min_audio_len <= max_audio_len <= 30")
	return args


def normalize_text(text):
	text = unicodedata.normalize("NFKC", text).casefold()
	return " ".join("".join(char for char in text
							if not unicodedata.category(char).startswith("P")).split())


def word_error_rate(reference, hypothesis):
	from jiwer import process_words

	reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
	if not reference:
		return float(len(hypothesis.split()))
	result = process_words(reference, hypothesis)
	return (result.substitutions + result.deletions + result.insertions) / len(reference.split())


def resolve_manifests(inputs):
	paths = []
	for value in inputs:
		path = Path(value).resolve()
		candidates = sorted(p for p in path.iterdir()
							if p.is_file() and p.suffix.lower() in (".json", ".jsonl")) \
			if path.is_dir() else [path]
		if not candidates:
			raise ValueError(f"目录内没有 JSON/JSONL 清单：{path}")
		for candidate in candidates:
			if not candidate.is_file():
				raise FileNotFoundError(candidate)
			if candidate not in paths:
				paths.append(candidate)
	return paths


def resolve_audio_path(value, manifest):
	path = Path(value).expanduser()
	# 优先保持 reader.py 的当前工作目录语义，再尝试项目根目录及清单目录。
	candidates = [path] if path.is_absolute() else [Path.cwd() / path,
												   PROJECT_ROOT / path, manifest.parent / path]
	for candidate in candidates:
		if candidate.is_file():
			return candidate.resolve()
	raise FileNotFoundError(f"找不到音频：{value}（清单 {manifest}）")


def prepare_record(record, manifest, min_duration, max_duration):
	"""返回保留原始元数据的记录和 16 kHz 单声道波形；超出时长返回 None。"""
	import soxr
	import numpy as np
	import soundfile as sf

	row = copy.deepcopy(record)
	if "audio_filepath" in row:
		row["audio"] = {"path": row["audio_filepath"]}
		if "offset" in row:
			start = float(row["offset"])
			row["audio"].update(start_time=start, end_time=start + float(row["duration"]))
		row["sentence"] = row.get("text", row.get("answer", ""))
		if not row.get("language"):
			row["language"] = row.get("source_lang") or row.get("target_lang")
	if "sentence" not in row:
		row["sentence"] = "".join(segment["text"] for segment in row["sentences"])
	if not isinstance(row["sentence"], str):
		raise ValueError("sentence 必须是字符串")
	audio = row["audio"]
	path = resolve_audio_path(audio["path"], manifest)
	with sf.SoundFile(str(path)) as stream:
		sample_rate = stream.samplerate
		if ("start_time" in audio) != ("end_time" in audio):
			raise ValueError("start_time 和 end_time 必须同时提供")
		start, stop = 0, len(stream)
		if "start_time" in audio:
			begin, end = float(audio["start_time"]), float(audio["end_time"])
			if not math.isfinite(begin) or not math.isfinite(end) or not 0 <= begin < end:
				raise ValueError("音频切片需要有限的 0 <= start_time < end_time")
			start, stop = int(begin * sample_rate), int(end * sample_rate)
			if stop > len(stream) or start >= stop:
				raise ValueError("音频切片超出文件范围或为空")
		duration = (stop - start) / sample_rate
		if not min_duration <= duration <= max_duration:
			return None
		stream.seek(start)
		waveform = stream.read(stop - start, dtype="float32", always_2d=True).mean(axis=1)
	if not np.isfinite(waveform).all():
		raise ValueError("音频包含非有限采样值")
	if sample_rate != 16000:
		waveform = soxr.resample(waveform, sample_rate, 16000)
	# 绝对路径使新清单移动后仍能定位原音频；保留切片信息和其他标注。
	audio["path"] = str(path)
	if "audio_filepath" in row:
		row["audio_filepath"] = str(path)
	row["duration"] = duration
	return row, waveform


class CanaryTranscriber:
    def __init__(self, args):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from utils.model_loader import ASR
        self.asr = ASR(args)
        self.language = args.language

    def __call__(self, waveforms):
        return self.asr(waveforms, [self.language] * len(waveforms))


def filter_dataset(args, transcribe=None):
	"""流式读取清单，批量识别；成功后才替换输出，异常时不留下不完整数据集。"""
	from tqdm import tqdm

	manifests = resolve_manifests(args.input_data)
	output = Path(args.output_data).resolve()
	if output in manifests:
		raise ValueError("输出不能覆盖任何输入清单")
	if output.exists() and not args.overwrite:
		raise FileExistsError(f"输出已存在：{output}；如需覆盖请指定 --overwrite")
	if output.suffix.lower() not in (".json", ".jsonl"):
		raise ValueError("output_data 必须使用 .json 或 .jsonl 后缀")
	if transcribe is None:
		transcribe = CanaryTranscriber(args)
	output.parent.mkdir(parents=True, exist_ok=True)
	stats = {"total": 0, "scored": 0, "kept": 0, "skipped_duration": 0}
	batch = []
	temporary_path = None
	try:
		with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
										 prefix=f".{output.name}.", suffix=".tmp", delete=False) as sink:
			temporary_path = Path(sink.name)

			def flush_batch():
				hypotheses = list(transcribe([waveform for _, waveform in batch]))
				if len(hypotheses) != len(batch):
					raise ValueError("Canary 返回的识别结果数量与 batch 不一致")
				for (row, _), hypothesis in zip(batch, hypotheses):
					wer = word_error_rate(row["sentence"], hypothesis)
					stats["scored"] += 1
					if wer > args.wer_threshold:
						row["canary_hypothesis"] = hypothesis
						row["wer"] = wer
						sink.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
						stats["kept"] += 1
				batch.clear()

			with tqdm(desc="Canary WER 筛选", unit="条") as progress:
				for manifest in manifests:
					with manifest.open(encoding="utf-8") as source:
						for line_number, line in enumerate(source, 1):
							if not line.strip():
								continue
							try:
								row = json.loads(line)
								prepared = prepare_record(row, manifest, args.min_audio_len,
														  args.max_audio_len)
							except Exception as exc:
								raise ValueError(f"{manifest}:{line_number}: {exc}") from exc
							stats["total"] += 1
							if prepared is None:
								stats["skipped_duration"] += 1
							else:
								batch.append(prepared)
							if len(batch) == args.batch_size:
								flush_batch()
								progress.set_postfix(kept=stats["kept"], scored=stats["scored"])
							progress.update(1)
				if batch:
					flush_batch()
		os.replace(temporary_path, output)
	finally:
		if temporary_path is not None:
			temporary_path.unlink(missing_ok=True)
	print(json.dumps({**stats, "wer_threshold": args.wer_threshold,
					  "output_data": str(output)}, ensure_ascii=False, indent=2))
	return stats


if __name__ == "__main__":
	filter_dataset(parse_args())
