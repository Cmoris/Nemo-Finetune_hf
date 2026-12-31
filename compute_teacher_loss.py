"""使用 BF16 前向和模型内置 loss，统计训练集教师 CE 阈值 t。

单进程运行；按有效 token 数加权汇总各 batch 的内置 CE。
这不是逐样本等权均值，不提供逐样本最大 loss 或建议 k_start。
不使用随机数据增强，不生成文本，不进行反向传播；坏样本直接报错。
--dataset librispeech 或 commonvoice 选择预设训练路径和独立输出文件。
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.model_loader import load_teacher
from utils.canary_batch import teacher_batch


def summarize_losses(losses, token_counts):
    if not losses or any(not math.isfinite(x) or x < 0 for x in losses):
        raise ValueError("需要至少一个有效 batch，且所有 loss 必须为非负有限值")
    if len(losses) != len(token_counts) or any(n <= 0 for n in token_counts):
        raise ValueError("每个 batch 必须提供正的有效 token 数")
    total_tokens = sum(token_counts)
    return {
        "num_batches": len(losses),
        "num_valid_tokens": total_tokens,
        "teacher_loss_threshold": math.fsum(x * n for x, n in zip(losses, token_counts)) / total_tokens,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher_model", default="nvidia/canary-1b-v2")
    parser.add_argument("--teacher_adapter", default=None, help="可选教师 LoRA 适配器")
    parser.add_argument("--dataset", choices=["librispeech", "commonvoice"], default="librispeech",
                        help="选择数据集预设；两者均默认英语，与对应训练脚本一致")
    parser.add_argument("--train_data", default=None,
                        help="可选：覆盖预设训练 JSON/JSONL 文件或目录")
    parser.add_argument("--output", default=None, help="可选：覆盖数据集独立的统计 JSON 输出路径")
    parser.add_argument("--language", default="en", help="传 None 表示多语言")
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--min_audio_len", type=float, default=0.5)
    parser.add_argument("--max_audio_len", type=float, default=30.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.train_data is None:
        args.train_data = {
            "librispeech": "dataset/trainset/LibriSpeech",
            "commonvoice": "dataset/trainset/CommonVoice/train.json",
        }[args.dataset]
    if args.output is None:
        args.output = f"results/teacher_loss_{args.dataset}.json"
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("batch_size 必须大于 0，num_workers 必须非负")
    if not 0.5 <= args.min_audio_len <= args.max_audio_len <= 30:
        parser.error("要求 0.5 <= min_audio_len <= max_audio_len <= 30")
    if args.language.lower() == "none":
        args.language = None
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    from utils.reader import CustomDataset
    from evaluation import AnalysisDataset, collate_audio
    if args.timestamps or args.task != "transcribe":
        raise ValueError("Only Canary transcript targets are supported")
    args.bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    teacher, processor = load_teacher(args)
    teacher.to(device)
    dataset = AnalysisDataset(CustomDataset(args.train_data, language=args.language, min_duration=args.min_audio_len,
                                             max_duration=args.max_audio_len, max_sentence=1000))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_audio)
    losses, token_counts = [], []
    with torch.inference_mode():
        for batch in tqdm(loader):
            inputs = teacher_batch(processor, batch["waves"], batch["references"], batch["languages"], True)
            inputs = {k: v.to(device=device, dtype=teacher.dtype if v.is_floating_point() else v.dtype)
                      for k, v in inputs.items()}
            end = processor.tokenizer.convert_tokens_to_ids("<|nodiarize|>")
            prompt = inputs["decoder_input_ids"].eq(end)
            if not prompt.any(-1).all():
                raise ValueError("Teacher must provide Canary 2 ASR prompts")
            inputs["labels"].masked_fill_(prompt.cumsum(-1).eq(0), -100)
            num_tokens = inputs["labels"].ne(-100).sum()
            if not num_tokens:
                raise ValueError("Batch has no valid labels")
            losses.append(teacher(**inputs, use_cache=False).loss.float().item())
            token_counts.append(num_tokens.item())
    result = {
        "dataset": args.dataset,
        "teacher_model": args.teacher_model, "teacher_adapter": args.teacher_adapter,
        "train_data": args.train_data, "language": args.language, "task": args.task,
        "timestamps": args.timestamps, "min_audio_len": args.min_audio_len,
        "max_audio_len": args.max_audio_len,
        "dtype": str(teacher.dtype), "batch_size": args.batch_size,
        "num_samples": len(dataset),
        "reduction": "valid_token_weighted_mean_of_builtin_batch_ce",
        **summarize_losses(losses, token_counts),
        "per_batch_losses": losses,
        "per_batch_valid_tokens": token_counts,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if not key.startswith("per_batch_")},
                     ensure_ascii=False, indent=2))
    print(f"已保存：{output}")


if __name__ == "__main__":
    main()
