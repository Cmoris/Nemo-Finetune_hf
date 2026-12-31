"""Measure end-to-end Canary recognition speed including feature extraction."""
import argparse
from pathlib import Path
import sys
import time

import torch

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer import inference_args, read_audio
from train import boolean
from utils.model_loader import ASR


def main(int8=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio_path", required=True)
    parser.add_argument("--infer_num", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--use_int8", dest="int8", type=boolean, default=argparse.SUPPRESS)
    parser.set_defaults(int8=int8, device="cpu" if int8 else "auto")
    args = inference_args(parser)
    if args.infer_num < 1 or args.batch_size < 1:
        parser.error("Positive infer_num and batch_size required")
    model = ASR(args)
    audio = read_audio(args.audio_path)
    chunks = [audio[start:start + 480000] for start in range(0, len(audio), 480000)]
    if not len(audio):
        raise ValueError("Empty audio")
    def transcribe():
        result = []
        for start in range(0, len(chunks), args.batch_size):
            group = chunks[start:start + args.batch_size]
            result += model(group, [args.language] * len(group))
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        return result

    print(" ".join(transcribe()))
    start = time.perf_counter()
    for _ in range(args.infer_num):
        transcribe()
    duration = len(audio) / 16000
    seconds = (time.perf_counter() - start) / args.infer_num
    print(f"device={model.device} int8={args.int8} audio={duration:.3f}s "
          f"latency={seconds:.4f}s RTF={seconds/duration:.5f} speed={duration/seconds:.2f}x")


if __name__ == "__main__":
    main()
