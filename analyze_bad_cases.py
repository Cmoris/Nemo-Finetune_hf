import argparse
import bisect
import json
import math
import os
import platform
from pathlib import Path
from typing import Union, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from utils.model_loader import ASR
from utils.reader import CustomDataset
from evaluation import manifest_loader
from utils.text_processor import TextProcess

def parse_bins(value):
    try:
        edges = [float(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("分桶边界必须为逗号分隔的数字") from exc
    if (not edges or edges[0] != 0 or any(not math.isfinite(x) for x in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise argparse.ArgumentTypeError("分桶边界必须从0开始、严格递增且为有限数字")
    return edges


def parse_args():
    from utils.utils import add_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    options = [
        ("test_data", str, "dataset/test.json", "测试JSON/JSONL文件或目录（仅当前层）"),
        ("model_path", str, "nvidia/canary-180m-flash", "完整模型或LoRA检查点"),
        ("base_model", str, None, "processor来源；加载LoRA时必须指定"),
        ("lora_enable", bool, False, "是否加载未合并的LoRA/AdaLoRA"),
        ("max_new_tokens", int, 255, "生成文本的最大token数"),
        ("batch_size", int, 8, "每个进程的batch size"),
        ("num_workers", int, 8, "数据加载进程数"),
        ("language", str, "English", "语言全称或简写，None表示多语言"),
        ("timestamps", bool, False, "是否使用时间戳标签"),
        ("min_audio_len", float, 0.5, "最小音频时长（秒），按清单过滤"),
        ("max_audio_len", float, 30, "最大音频时长（秒），按清单过滤"),
        ("local_files_only", bool, True, "仅从本地加载模型"),
    ]
    for name, dtype, default, help_text in options:
        add_arguments(name, dtype, default, help_text, argparser=parser)
    parser.add_argument("--target_language", default="en")
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    parser.add_argument("--output_dir", default="results/bad_case_analysis", help="JSON输出目录")
    parser.add_argument("--duration_bins", type=parse_bins, default=parse_bins("0,2,5,10,15,20,25,30"),
                        help="音频时长分桶下界（秒），逗号分隔")
    parser.add_argument("--label_length_bins", type=parse_bins, default=parse_bins("0,5,10,20,30,50,100,200"),
                        help="label长度分桶下界，逗号分隔")
    parser.add_argument("--label_length_unit", choices=["words", "chars"], default="words",
                        help="按归一化label的词数或非空白字符数分桶；不改变WER分词方式")
    parser.add_argument("--bad_case_wer", type=float, default=0.5, help="bad case的WER下限，允许大于1")
    args = parser.parse_args()
    if not math.isfinite(args.bad_case_wer) or args.bad_case_wer < 0:
        parser.error("--bad_case_wer 必须是非负有限数值")
    if args.batch_size < 1 or args.num_workers < 0 or args.max_new_tokens < 1:
        parser.error("batch_size/max_new_tokens必须为正，num_workers必须非负")
    return args


from evaluation import AnalysisDataset, collate_audio as AnalysisCollator


def score_sample(metadata, prediction, reference, unit, threshold):
    """同时兼容 jiwer 旧版/新版；空参考的 WER 为 null，仍记录插入错误。"""
    import jiwer

    reference_words = len(reference.split())
    if not reference_words:
        counts = dict(substitutions=0, deletions=0, insertions=len(prediction.split()), hits=0)
    elif hasattr(jiwer, "process_words"):
        result = jiwer.process_words(reference, prediction)
        counts = {key: int(getattr(result, key))
                  for key in ("substitutions", "deletions", "insertions", "hits")}
    else:
        result = jiwer.compute_measures(reference, prediction)
        counts = {key: int(result[key])
                  for key in ("substitutions", "deletions", "insertions", "hits")}
    errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    wer = errors / reference_words if reference_words else None
    label_chars = sum(not char.isspace() for char in reference)
    return {
        **metadata, "decoded_preds": prediction, "decoded_labels": reference,
        "label_words": reference_words, "label_chars": label_chars,
        "label_length": reference_words if unit == "words" else label_chars,
        **counts, "errors": errors, "wer": wer,
        "is_bad_case": errors > 0 and (wer is None or wer >= threshold),
    }


def summarize(samples):
    counts = {key: sum(row[key] for row in samples)
              for key in ("substitutions", "deletions", "insertions", "hits", "errors", "label_words")}
    valid_wers = [row["wer"] for row in samples if row["wer"] is not None]
    n = len(samples)
    bad_count = sum(row["is_bad_case"] for row in samples)
    return {
        "count": n, "bad_case_count": bad_count,
        "bad_case_rate": bad_count / n if n else None,
        **counts,
        "wer": counts["errors"] / counts["label_words"] if counts["label_words"] else None,
        "mean_sample_wer": sum(valid_wers) / len(valid_wers) if valid_wers else None,
        "empty_reference_count": n - len(valid_wers),
        "mean_duration": sum(row["duration"] for row in samples) / n if n else None,
        "mean_label_length": sum(row["label_length"] for row in samples) / n if n else None,
    }


def bucket_info(edges, index):
    lower = edges[index]
    upper = edges[index + 1] if index + 1 < len(edges) else None
    return {"range": f"[{lower:g}, {upper if upper is not None else 'inf'})",
            "min_inclusive": lower, "max_exclusive": upper}


def bucket_index(value, edges):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"分桶值必须是非负有限数值：{value}")
    return bisect.bisect_right(edges, value) - 1


def write_reports(samples, args):
    """只在rank 0上合并统计；每条样本恰好落入一个桶，空桶也保留。"""
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    durations = [[] for _ in args.duration_bins]
    lengths = [[] for _ in args.label_length_bins]
    joint = [[[] for _ in args.label_length_bins] for _ in args.duration_bins]
    for row in samples:
        i = bucket_index(row["duration"], args.duration_bins)
        j = bucket_index(row["label_length"], args.label_length_bins)
        durations[i].append(row)
        lengths[j].append(row)
        joint[i][j].append(row)
    # 空参考且有插入的样本单独视为bad case，排序放在有限WER之前。
    bad_cases = sorted((row for row in samples if row["is_bad_case"]),
                       key=lambda row: (row["wer"] if row["wer"] is not None else math.inf,
                                        row["errors"]), reverse=True)
    reports = {
        "all_samples.json": samples,
        "bad_cases.json": bad_cases,
        "duration_stats.json": [
            {**bucket_info(args.duration_bins, i), **summarize(rows)}
            for i, rows in enumerate(durations)],
        "label_length_stats.json": [
            {**bucket_info(args.label_length_bins, i), "unit": args.label_length_unit, **summarize(rows)}
            for i, rows in enumerate(lengths)],
        "duration_label_stats.json": [
            {"duration_bucket": bucket_info(args.duration_bins, i),
             "label_length_bucket": bucket_info(args.label_length_bins, j),
             "label_length_unit": args.label_length_unit, **summarize(rows)}
            for i, group in enumerate(joint) for j, rows in enumerate(group)],
        "summary.json": {
            "config": vars(args), **summarize(samples),
            "notes": [
                "WER=(S+D+I)/参考词数，按空白分词，与evaluation.py保持一致；不额外对中文分词。",
                "分桶WER由错误总数/参考词总数计算；mean_sample_wer为非空参考样本WER的算术平均。",
                "WER为比率而非百分数，可大于1；空桶/零参考词数时为null，空参考插入仍计入总错误数。",
                "label长度基于归一化文本，words按空白分词，chars不计空白。",
                "时长为实际读取片段重采样后、模型padding/truncation前的时长（秒）。",
                "沿用evaluation的数据过滤：清单时长范围和原始label长度1至200字符。",
                "bad case要求有错误且WER>=阈值；空参考有插入也列入。",
            ],
        },
    }
    for name, report in reports.items():
        with (output / name).open("w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"分析完成：样本数={len(samples)}, bad cases={len(bad_cases)}, "
          f"WER={reports['summary.json']['wer']}，JSON目录：{output}")


def main(args, rank=0, world_size=1, local_rank=0):

    if platform.system() == "Windows":
        args.num_workers = 0
    if args.timestamps:
        raise ValueError("Canary Flash requires --timestamps False")
    args.device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    recognizer = ASR(args)
    loader, total = manifest_loader(args, rank, world_size)
    normalizer = TextProcess(normalize=True, case="lower", half_full="half", remove_marks=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shard = output / f"samples.rank{rank}.jsonl"
    with shard.open("w", encoding="utf-8") as stream:
        for batch in tqdm(loader, desc=f"rank {rank}", position=rank):
            predictions = recognizer(batch["waves"], batch["languages"])
            references = batch["references"]
            for metadata, prediction, reference in zip(batch["metadata"], predictions, references):
                result = score_sample(metadata, normalizer(prediction), normalizer(reference),
                                      args.label_length_unit, args.bad_case_wer)
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        samples = []
        for shard_rank in range(world_size):
            with (output / f"samples.rank{shard_rank}.jsonl").open(encoding="utf-8") as stream:
                samples.extend(json.loads(line) for line in stream)
        if len(samples) != total or any(row["sample_index"] != i for i, row in enumerate(samples)):
            raise ValueError("分析分片不完整或样本索引错位")
        write_reports(samples, args)
        for shard_rank in range(world_size):
            (output / f"samples.rank{shard_rank}.jsonl").unlink()


if __name__ == "__main__":
    args = parse_args()
    import torch
    import torch.distributed as dist

    from utils.utils import print_arguments

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    try:
        if world_size > 1:
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        if rank == 0:
            print_arguments(args)
        main(args, rank, world_size, local_rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
