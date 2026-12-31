"""Fine-tune Canary Flash or run the shared distillation training loop."""
import argparse
from pathlib import Path

import torch
from transformers import TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from canary import STUDENT, TEACHER
from utils.canary_batch import CanaryCollator
from utils.reader import CustomDataset


def boolean(value):
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    raise argparse.ArgumentTypeError("请输入 True 或 False")


def parse_args(argv=None, distil=False, parser=None):
    parser = parser or argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student_model", "--base_model", "--model_path", default=STUDENT)
    parser.add_argument("--train_data", nargs="+", default=["dataset/train.json"])
    parser.add_argument("--test_data", nargs="+")
    parser.add_argument("--output_dir", default="output/distillation" if distil else "output/finetune")
    parser.add_argument("--architecture", choices=["canary", "transformer"], default="canary")
    parser.add_argument("--from_scratch", type=boolean, nargs="?", const=True, default=False)
    parser.add_argument("--processor_name")
    for key, value in dict(sampling_rate=16000, num_mel_bins=128, n_fft=512, hop_length=160,
                           d_model=256, encoder_layers=6, decoder_layers=4, encoder_attention_heads=4,
                           decoder_attention_heads=4, encoder_ffn_dim=1024, decoder_ffn_dim=1024,
                           max_source_positions=1500, max_target_positions=1024).items():
        parser.add_argument("--" + key, type=int, default=value)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dataset_type", default="auto", choices=("auto", "canary", "manifest", "binary"))
    parser.add_argument("--push_to_hub", type=boolean, default=False)
    parser.add_argument("--hub_model_id")
    parser.add_argument("--target_language", default="en")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--timestamps", type=boolean, default=False)
    parser.add_argument("--warmup_ratio", type=float, default=0.0)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--use_compile", type=boolean, default=False)
    parser.add_argument("--teacher_adapter")
    parser.add_argument("--max_sentence", type=int, default=1000)
    parser.add_argument("--min_sentence", type=int, default=1)

    parser.add_argument("--gradient_checkpointing", type=boolean, default=False)
    parser.add_argument("--initial_adapter", "--initial_adapter_path")
    parser.add_argument("--use_8bit", type=boolean, default=False)
    parser.add_argument("--use_adalora", type=boolean, default=False)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--language", default="en")
    parser.add_argument("--augment_config_path")
    parser.add_argument("--resume_from_checkpoint")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    parser.add_argument("--num_workers", type=int, default=0)
    for name, default in [
        ("per_device_train_batch_size", 2), ("per_device_eval_batch_size", 2),
        ("gradient_accumulation_steps", 1), ("warmup_steps", 50), ("max_steps", -1),
        ("eval_steps", 1000), ("save_steps", 1000), ("logging_steps", 100),
        ("save_total_limit", 5), ("seed", 42),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in [
        ("learning_rate", 1e-5), ("num_train_epochs", 3.0), ("max_grad_norm", 1.0),
        ("min_audio_len", 0.5), ("max_audio_len", 30.0),
    ]:
        parser.add_argument("--" + name, type=float, default=default)
    for name in ["fp16", "bf16", "local_files_only", "lora_enable", "freeze_encoder"]:
        parser.add_argument("--" + name, type=boolean, nargs="?", const=True, default=False)
    parser.add_argument("--punctuation", type=boolean, default=True)
    if distil:
        parser.add_argument("--teacher_model", default=TEACHER)
        parser.add_argument("--lambda", "--loss_lambda", "--alpha", "--loss-lambda", dest="loss_lambda", type=float,
                            default=0.5, help="CE 权重，KL 权重为 1-lambda")
        parser.add_argument("--temperature", type=float, default=1.5)
    else:
        parser.set_defaults(loss_lambda=1.0)
    args = parser.parse_args(argv)
    if not hasattr(args, "temperature"):
        args.temperature = 1.5
    if args.architecture == "transformer" and distil:
        parser.error("For KD use the Flash architecture")
    if (args.sampling_rate, args.num_mel_bins, args.n_fft, args.hop_length) != (16000, 128, 512, 160):
        parser.error("Canary requires sampling_rate=16000, num_mel_bins=128, n_fft=512 and hop_length=160")
    if args.use_adalora and args.max_steps <= 0:
        parser.error("AdaLoRA rank scheduling needs a positive --max_steps")
    if args.use_adalora and not args.lora_enable:
        parser.error("AdaLoRA requires --lora_enable True")
    if args.use_8bit and not args.lora_enable:
        parser.error("--use_8bit requires --lora_enable True")
    if args.timestamps:
        parser.error("Flash ASR 训练需要 --timestamps False")
    if args.resume_from_checkpoint and args.resume_from_checkpoint.lower() in ("none", "false"):
        args.resume_from_checkpoint = None
    if args.resume_from_checkpoint and args.resume_from_checkpoint.lower() == "true":
        args.resume_from_checkpoint = "auto"
    if args.resume_from_checkpoint == "auto":
        args.resume_from_checkpoint = get_last_checkpoint(args.output_dir) if Path(args.output_dir).is_dir() else None
    if not 0 <= args.loss_lambda <= 1 or args.temperature <= 0:
        parser.error("要求 0 <= lambda <= 1 且 temperature > 0")
    if args.fp16 and args.bf16:
        parser.error("fp16 和 bf16 只能选一个")
    if not 0.5 <= args.min_audio_len <= args.max_audio_len <= 30:
        parser.error("要求 0.5 <= min_audio_len <= max_audio_len <= 30")
    if args.save_steps <= 0 or args.logging_steps <= 0:
        parser.error("save_steps 和 logging_steps 必须为正整数")
    if args.test_data and (args.eval_steps <= 0 or args.save_steps % args.eval_steps):
        parser.error("启用验证时 save_steps 应为 eval_steps 的正整数倍")
    return args


def dataset(paths, args, train=False):
    data = CustomDataset(paths, language=args.language, min_duration=args.min_audio_len,
                         max_duration=args.max_audio_len, min_sentence=args.min_sentence, max_sentence=args.max_sentence,
                         augment_config_path=args.augment_config_path if train else None)
    if not len(data):
        raise ValueError(f"过滤后数据为空，请检查清单和音频长度：{paths}")
    return data


def main(argv=None, distil=False, trainer_class=None, args=None, trainer_kwargs=None):
    if trainer_class is None:
        from train_distil import DistillationTrainer
        trainer_class = DistillationTrainer
    args = args or parse_args(argv, distil)
    set_seed(args.seed)
    train_data = dataset(args.train_data, args, train=True)
    eval_data = dataset(args.test_data, args) if args.test_data else None
    options = TrainingArguments(
        output_dir=args.output_dir, local_rank=args.local_rank, seed=args.seed,
        learning_rate=args.learning_rate, num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay, push_to_hub=args.push_to_hub, hub_model_id=args.hub_model_id,
        max_steps=args.max_steps, warmup_steps=args.warmup_ratio or args.warmup_steps, max_grad_norm=args.max_grad_norm,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        bf16=args.bf16, fp16=args.fp16, dataloader_num_workers=args.num_workers,
        eval_strategy="steps" if eval_data else "no", eval_steps=args.eval_steps,
        logging_steps=args.logging_steps, save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        load_best_model_at_end=bool(eval_data), metric_for_best_model="eval_loss" if eval_data else None,
        greater_is_better=False, prediction_loss_only=True, remove_unused_columns=False,
        label_names=["labels"], ddp_find_unused_parameters=False, report_to=args.report_to, torch_compile=args.use_compile, gradient_checkpointing=args.gradient_checkpointing,
    )
    from utils.model_loader import load_student, load_teacher
    student, tokenizer = load_student(args)
    teacher = processor = None
    if distil and (args.loss_lambda < 1 or trainer_class.__name__ != "DistillationTrainer"):
        teacher, processor = load_teacher(args)
    extra = dict(trainer_kwargs or {})
    if hasattr(trainer_class, "prepare_models"):
        extra.update(trainer_class.prepare_models(student, teacher, args))
    if trainer_class.__name__ == "EncoderDistillationTrainer":
        if student.config.decoder_config.hidden_size != teacher.config.encoder_config.hidden_size:
            raise ValueError("The frozen Canary 1B encoder must match the Flash projected width")
        teacher.model.decoder = None
        teacher.proj_out = None
    trainer = trainer_class(
        model=student, teacher_model=teacher, loss_lambda=args.loss_lambda, temperature=args.temperature,
        args=options, train_dataset=train_data, eval_dataset=eval_data,
        data_collator=CanaryCollator(tokenizer, processor, args.punctuation, args.architecture == "transformer",
                                    args.target_language if args.task == "translate" else None), **extra,
    )
    if args.use_adalora and args.lora_enable:
        from utils.callback import RankSchedule
        trainer.add_callback(RankSchedule())
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(str(Path(args.output_dir) / "checkpoint-final"))
    if args.push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
