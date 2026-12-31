# 仅优化策略

```bash
python train_policy.py --train_data dataset/train.json --reward_data dataset/reward.json --test_data dataset/dev.json --output_dir output/policy
```

主学生保持冻结。临时学生在训练批次上学习，奖励清单衡量更新前后的识别误差。策略验证结束时恢复随机状态。检查点只含 `qformer_policy.pt`，可将该文件传给 v3 的 `--qformer_model`。此入口不保存优化器或学生，无法通过 `--resume_from_checkpoint` 完整续训。
