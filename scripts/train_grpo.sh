#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单机双卡：直接修改 GPU 编号和每机进程数。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

# 建议把 base_model 改成已合并的 SFT 模型目录；SFT LoRA 可添加 --initial_adapter。
# 自定义 model/transformer.py：将 base_model 改为训练好的 Transformer 检查点目录。
# 若检查点未保存 processor，添加 --processor_path nvidia/canary-180m-flash（须与 SFT 使用的相同）。
# 其他未注册的模型可添加 --model_class model.my_transformer:MyTransformerForConditionalGeneration。
# 模型必须支持 HF 语音 encoder-decoder 接口，并匹配当前 CanaryProcessor 的 log-Mel/词表。
# LoRA 自动选择可调用的投影/FFN；特殊结构可添加 --lora_target_modules linear1 linear2。
# 每卡 16 条音频，每条生成 4 个候选；双卡累积 1 次，全局音频 batch=32。
# 断点续训时添加 --resume_from_checkpoint output/grpo/canary-180m-flash/checkpoint-1000。
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_grpo.py \
    --base_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/LibriSpeech \
    --test_data dataset/devset/LibriSpeech \
    --output_dir output/grpo_sft_cispo \
    --language en \
    --task transcribe \
    --reward_metric wer \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --num_workers 4 \
    --learning_rate 1e-6 \
    --num_train_epochs 3 \
    --num_generations 4 \
    --max_new_tokens 128 \
    --temperature 1.0 \
    --beta 0.04 \
    --loss_type cispo \
    --fp16 True \
    --use_8bit False \
    --eval_steps 5000 \
    --save_steps 5000 \
    --logging_steps 100
