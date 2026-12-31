"""Evaluate complete Flash, LoRA or native HF Canary checkpoints on ASR manifests."""
import argparse
import json
import os
from pathlib import Path

from jiwer import wer, cer, process_words
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from infer import inference_args
from train import boolean
from utils.model_loader import ASR
from utils.reader import CustomDataset
from utils.text_processor import TextProcess


def get_word_error_counts(reference, prediction):
    result = process_words(reference, prediction)
    return result.substitutions, result.deletions, result.insertions, result.hits


class AnalysisDataset:
    """Fail on bad audio rather than replacing a row and corrupting its provenance."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset.data_list[index]
        try:
            wave, _, text, language = self.dataset._get_list_data(index)
            if not len(wave):
                raise ValueError("Empty audio")
            return {"wave": wave, "language": language or self.dataset.language,
                    "metadata": {"sample_index": index, "audio": row["audio"],
                                 "duration": len(wave) / self.dataset.sample_rate,
                                 "manifest_duration": row["duration"], "raw_label": text}}
        except Exception as exc:
            raise RuntimeError(f"Failed to load index={index}, audio={row.get('audio')}") from exc


def collate_audio(samples):
    return dict(waves=[s["wave"] for s in samples], languages=[s["language"] for s in samples],
                metadata=[s["metadata"] for s in samples],
                references=[s["metadata"]["raw_label"] for s in samples])


def manifest_loader(args, rank=0, world_size=1):
    data = AnalysisDataset(CustomDataset(args.test_data, language=args.language, min_duration=args.min_audio_len,
                                         max_duration=args.max_audio_len, max_sentence=1000))
    if not len(data):
        raise ValueError("No test recordings passed manifest and duration filters")
    shard = range(len(data) * rank // world_size, len(data) * (rank + 1) // world_size)
    return DataLoader(Subset(data, shard), batch_size=args.batch_size, collate_fn=collate_audio,
                      num_workers=args.num_workers), len(data)


def evaluate(args, rank=0, world_size=1):
    recognizer = ASR(args)
    loader, count = manifest_loader(args, rank, world_size)
    normalize = TextProcess(normalize=True, case="lower", half_full="half", remove_marks=args.remove_pun)
    path = Path(args.result_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shard = path.with_name(f"{path.name}.rank{rank}.jsonl")
    with shard.open("w", encoding="utf8") as out:
        for batch in tqdm(loader, disable=rank != 0):
            predictions = recognizer(batch["waves"], batch["languages"])
            for meta, lang, hypothesis in zip(batch["metadata"], batch["languages"], predictions, strict=True):
                ref, hyp = normalize(meta["raw_label"]), normalize(hypothesis)
                counts = get_word_error_counts(ref, hyp)
                row = dict(meta, language=lang, reference=ref, prediction=hyp, decoded_labels=ref, decoded_preds=hyp,
                           substitutions=counts[0], deletions=counts[1], insertions=counts[2], hits=counts[3])
                print(json.dumps(row, ensure_ascii=False), file=out)
    if world_size > 1:
        dist.barrier()
    if rank:
        return
    refs, hyps = [], []
    with path.open("w", encoding="utf8") as out:
        for worker in range(world_size):
            file = path.with_name(f"{path.name}.rank{worker}.jsonl")
            with file.open(encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["sample_index"] != len(refs):
                        raise ValueError("Evaluation results are out of order")
                    refs.append(row["reference"])
                    hyps.append(row["prediction"])
                    out.write(line)
            file.unlink()
    if len(refs) != count:
        raise ValueError("Evaluation is incomplete")
    metric = wer if args.metric == "wer" else cer
    print(f"{args.metric.upper()} = {metric(refs, hyps):.2%} ({count} samples)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_data", nargs="+", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--min_audio_len", type=float, default=0.5)
    parser.add_argument("--max_audio_len", type=float, default=30.0)
    parser.add_argument("--remove_pun", type=boolean, default=True)
    parser.add_argument("--metric", choices=["wer", "cer"], default="wer")
    parser.add_argument("--result_path", default="evaluation_results.jsonl")
    args = inference_args(parser)
    rank, size = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if size > 1:
        cuda = args.use_gpu and torch.cuda.is_available() and args.device != "cpu"
        if cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        evaluate(args, rank, size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
