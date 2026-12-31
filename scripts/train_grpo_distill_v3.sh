#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 多卡数据并行（torchrun）；--bf16 True：teacher bf16 + student 前向 bf16 autocast，FP32 主权重/损失/策略；直接修改参数。每张卡需容纳 teacher、主 student、一个临时 student。
# nproc_per_node 必须等于 CUDA_VISIBLE_DEVICES 中的卡数；断点续训必须用相同卡数。
# per_device_* batch 是每张卡的 batch，全局 batch = 8 x 2 = 16。
# 3 epoch：LibriSpeech 960h 共 281241 条，281241 x 3 / 16 ≈ 52733 iter。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1
# 避免 spawn worker 中 Conda MKL 的 INTEL 线程层与 PyTorch libgomp 冲突。
export MKL_THREADING_LAYER=GNU

# 奖励集与训练集必须分离；dev-other 用于选 checkpoint，最终测试另留 testset。
# w 为逐 token KL 强度：CE + w*T^2*KL。
# 临时 student 用 Beta 采样权重做 look-ahead，主 student 在此期间保持不变。
# 复用奖励更新 policy_update_steps 次，再用新 policy 的均值权重训练主 student。
# per_device_train_batch_size 为每卡实际输入大小，非梯度累积（有放回采样）。
# inner_steps 同时控制每个候选的虚拟更新步数和最终主 student 更新步数。
# DataLoader 并行读取和预处理；num_workers=0 时在主进程加载。
# 新建策略初始均值为 0.5；sampling_temperature=1 时为 Beta(20,20)，仍保留探索。
# 加载已有策略/续训不会重置为 0.5；首次更新 head 后梯度才传入 Q-Former/投影。
# Q-Former query 长度固定为 max_tokens，独立于生成上限 max_new_tokens。
# 仅加载策略：添加 --qformer_model 指向策略文件或 checkpoint 目录，旧版策略也可用。
# 完整续训：添加 --resume_from_checkpoint 指向本版新流程保存的 checkpoint 目录。
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" train_grpo_distill_v3.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/grpo_distill_v3_1_t3_init0.5 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --warmup_steps 50 \
    --policy_learning_rate 1e-4 \
    --num_iterations 52733 \
    --inner_steps 1 \
    --policy_update_steps 1 \
    --num_generations 4 \
    --reward_batches 2 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.5 \
    --temperature 1.5 \
    --sampling_temperature 3.0 \
    --beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 2500 \
    --save_steps 2500 \
    --seed 42 \
    --bf16 True
