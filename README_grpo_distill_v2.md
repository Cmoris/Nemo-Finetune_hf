# v2 候选动作回放

运行 `python train_grpo_distill_v2.py --train_data dataset/train.json --reward_data dataset/reward.json --test_data dataset/dev.json --num_generations 4 --inner_steps 1`。

每轮在相同的学生参数、优化器状态和随机状态下比较各组词元权重。用奖励集 WER 的变化选出最佳候选，再在主学生上回放该候选。训练集用于梯度更新，验证集用于比较检查点。与 [v3](README_grpo_distill_v3_v4.md) 比较时保持候选数和虚拟步数一致。
