"""Transcribe an audio file or directory with Canary."""
import argparse
from pathlib import Path

import soundfile as sf

from canary import STUDENT
from train import boolean
from utils.model_loader import ASR
from utils.reader import CustomDataset


def inference_args(parser):
    parser.add_argument("--model_path", "--model", default=STUDENT)
    parser.add_argument("--base_model")
    parser.add_argument("--assistant_model_path")
    parser.add_argument("--use_compile", type=boolean, default=False)
    parser.add_argument("--use_bettertransformer", type=boolean, default=False)
    parser.add_argument("--use_flash_attention_2", type=boolean, default=False)
    parser.add_argument("--adapter_path")
    parser.add_argument("--lora_enable", type=boolean, default=False)
    parser.add_argument("--use_gpu", type=boolean, default=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--language", default="en")
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=255)
    parser.add_argument("--local_files_only", type=boolean, default=False)
    parser.add_argument("--punctuation", type=boolean, default=True)
    parser.add_argument("--int8", type=boolean, default=False)
    parser.add_argument("--timestamps", type=boolean, default=False)
    parser.add_argument("--target_language", default="en")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    args = parser.parse_args()
    if args.timestamps:
        parser.error("Flash ASR requires --timestamps False")
    if args.num_beams <= 0 or not 1 <= args.max_new_tokens <= 1015:
        parser.error("num_beams must be positive and max_new_tokens in [1, 1015]")
    return args


def read_audio(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if rate != 16000:
        wave = CustomDataset.resample(wave, rate, 16000)
    return wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio_path", "--audio", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    args = inference_args(parser)
    path = Path(args.audio_path)
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3")) if path.is_dir() else [path]
    if not files or args.batch_size <= 0:
        parser.error("No audio files or invalid batch size")
    asr = ASR(args)
    for start in range(0, len(files), args.batch_size):
        batch = files[start:start+args.batch_size]
        texts = asr([read_audio(p) for p in batch], [args.language] * len(batch))
        for audio, text in zip(batch, texts, strict=True):
            print(f"{audio}\t{text}" if path.is_dir() else text)


if __name__ == "__main__":
    main()
