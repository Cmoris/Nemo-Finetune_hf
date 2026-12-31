# Canary Flash 微调与蒸馏

默认学生为 [nvidia/canary-180m-flash](https://huggingface.co/nvidia/canary-180m-flash/tree/main)，默认教师为 [nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)。基础微调和蒸馏使用 Transformers Trainer。Flash 的 ASR 语言为英语 en、德语 de、西班牙语 es、法语 fr。默认 en，清单中的样本语言优先。

## 安装和数据

使用 Python 3.11，先安装与设备匹配的 PyTorch，再在项目根目录执行以下命令。

```powershell
python -m pip install -r requirements.txt
```

`--train_data`、`--test_data` 可传一个或多个清单或目录。目录模式合并当前层的 .json 和 .jsonl 文件。每行一个样本，时长和偏移量的单位均为秒。支持以下两种格式。

```jsonl
{"audio":{"path":"clips/a.wav"},"sentence":"Good morning.","language":"en","duration":2.4}
{"audio_filepath":"clips/b.wav","text":"Guten Tag.","source_lang":"de","offset":1.2,"duration":1.8}
```

相对路径优先从运行目录查找，找不到时从清单所在目录查找。音频转为 16 kHz 单声道，默认过滤到 0.5 至 30 秒。使用 `--augment_config_path` 加载训练增强配置。无标点、无大小写的标注可加 `--punctuation false`。

## 训练

```powershell
python train.py --train_data dataset/train.json --test_data dataset/test.json --output_dir output/finetune
python train_distil.py --train_data dataset/train.json --test_data dataset/test.json --output_dir output/distillation --lambda 0.5 --temperature 1.5
```

- 默认全参数训练学生。可加 `--lora_enable` 训练注意力适配器，`--freeze_encoder` 冻结编码器。二者同时开启时只训练解码器适配器。
- 首次小批量验证可加 `--max_steps 1 --warmup_steps 0 --logging_steps 1 --save_steps 1 --eval_steps 1`。省略 `--test_data` 可关闭验证。
- 通过 `--fp16` 或 `--bf16` 启用混合精度。多卡示例为 `torchrun --standalone --nproc_per_node=2 train_distil.py --train_data dataset/train.json --bf16`。Bash 预设见 [微调脚本](scripts/train.sh) 和 [蒸馏脚本](scripts/train_distill.sh)，双卡示例为 `NPROC_PER_NODE=2 bash scripts/train_distill.sh`。预设脚本内直接设置数据目录、精度和批量大小。
- 用 `--resume_from_checkpoint auto` 从输出目录最新的数字检查点恢复，也可指定 `--resume_from_checkpoint output/distillation/checkpoint-1000`。保持基座和 LoRA 参数一致。训练结束时在输出目录的 `checkpoint-final` 保存学生或适配器。开启验证时选择验证损失最低的已保存检查点。
- 首次运行从 Hugging Face 获取模型。离线时传 `--local_files_only`，或用 `--student_model` 指定 Flash 的 .nemo 文件或本项目的完整检查点，用 `--teacher_model` 指定教师的 Transformers 目录，包括模型权重、配置、处理器、分词器和对话模板。LoRA 重载需要保留对应基座。
- Flash 需要使用本项目的 `canary.load_flash` 加载。原仓库发布的是 NeMo 归档，加载时映射权重到 Transformers Canary，并恢复 512 到 1024 维的投影、交错正余弦位置编码和各语种的 SentencePiece 偏移。运行时无需安装 NeMo。

## 损失与对齐

教师按 [Transformers Canary 训练示例](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/canary#training) 构造用户音频和助手转写，使用 `apply_chat_template` 与 `output_labels=True`。学生按 Flash 原始提示词和目标语言编码。两边的解码器输入与标签都只错开一位。学生的提示词和填充标签用 -100 屏蔽，保留转写和 EOS 的监督。

两个模型的词表和分词边界不同。蒸馏在两个解码器已读文本前缀相同的位置进行，将下一词元概率按首个可见字符、独立空格、结束符和特殊标记聚合，再计算教师到学生的 KL 散度。教师固定为推理模式。总损失为 `λ × CE + (1 − λ) × T² × KL`，其中 `--lambda 1` 只做监督微调并跳过教师加载，`--lambda 0` 只使用蒸馏损失。

## 推理与评估

```powershell
python infer.py --model_path output/distillation/checkpoint-final --audio_path sample.wav --language en
python evaluation.py --model_path output/distillation/checkpoint-final --test_data dataset/test.json --metric wer --result_path evaluation_results.jsonl
python -m unittest discover -s tests -v
```

推理入口处理短音频，支持完整模型和 LoRA 目录。评估可选 `wer` 或 `cer`，默认忽略大小写和标点。离线测试包含小模型保存与重载，以及依赖本机 Flash 缓存的真实权重和分词对齐测试。

## 训练入口

| 任务 | 入口和说明 |
| --- | --- |
| 预训练模型微调、LoRA、AdaLoRA | `train.py`、`finetune.py`、`merge_lora.py` |
| 随机初始化基线 | [声学 Transformer](README_transformer.md) |
| 固定权重、编码器、自适应蒸馏 | `train_distil.py`、`train_encoder_distil.py`、[AdaKD](README_ada_kd.md) |
| 在线采样和混合蒸馏 | `train_onpolicy_distil.py`、`train_mixed_distil.py`，用 `--on_policy_ratio` 设置在线 KL 占比 |
| 反事实蒸馏 | `train_counterfactual_kd.py`、`train_counterfactual_kd_beta.py`、`train_counterfactual_kd_beta_kappa.py` |
| 语音强化学习 | `train_grpo.py`、[RAD](README_rad.md) |
| 选择蒸馏权重 | `train_grpo_distill.py`、[v2](README_grpo_distill_v2.md)、[v3 至 v4](README_grpo_distill_v3_v4.md)、[仅训练策略](README_train_policy.md) |

策略训练使用三份互不重叠的数据。程序检查清单路径，划分数据时还需排除同一段音频跨清单重复。首次试跑可用以下命令，实际训练请增加迭代数。

```bash
python train_grpo_distill_v3.py --train_data dataset/train.json --reward_data dataset/reward.json --test_data dataset/dev.json --num_iterations 1 --num_generations 2 --inner_steps 1 --policy_update_steps 1 --output_dir output/v3
```

## 数据和诊断工具

- 在仓库根目录执行 `python -m tools.audiofolder --help` 查看音频目录转换参数。另有 `tools/ljspeech.py`、`tools/create_wenetspeech_data.py`、`tsv2json.py` 和 `trs2json.py`。转换清单不会扩展学生支持的语言。
- 用 `python -m tests.inspect_canary_padding --data dataset/test.json --plot` 导出填充示意图、特征数组和有效长度。红线标记有效帧的末端。
- `compute_teacher_loss.py` 统计教师损失，`probe_kd_weight.py` 和 `probe_kd_weight_wer.py` 探查不同蒸馏权重，`analyze_bad_cases.py` 和 `add_wer_summary.py` 汇总错误。结果记录见 [WER 表](wer_results.md)。
- `python -m tools.compute_speed_tf --help` 查看测速参数。原 CT2 入口 `tools.compute_speed_ct2` 使用 PyTorch CPU 动态 INT8，计时结果应注明后端。
- `trainers/` 中的采样、奖励和训练入口使用 Canary 音频输入。HTTP 采样服务通过 `python -m trainers.rollout_server --help` 配置。按需从 `requirements-optional.txt` 安装服务、旧指标插件、标点恢复或低比特适配器依赖。

## 移植和验证范围

源目录未包含 Android 应用工程，因此没有沿用其打包工作流。源目录中缺失的策略入口依据已有脚本和模型接口补写。离线集成测试用两套小型 Canary 模型检查训练、评估、保存与恢复。它们不能衡量真实教师的蒸馏效果。正式实验应另行验证完整模型、目标设备显存以及多卡通信。

[English](README_en.md) · [Q-Former](model/README_qformer_policy.md) · [实验设计](RL_KD_ASR_Research_Plan.md) · [策略消融](RL_KD_ASR_Research_Plan_v2.md)
