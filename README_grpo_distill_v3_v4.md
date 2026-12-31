# Q-Former 策略版本

沿用 [三份清单示例](README.md)，替换入口文件并为每个实验指定独立输出目录。各文件以 `train_grpo_distill_` 开头。

| 后缀 | 策略 |
| --- | --- |
| v3 | 对每个词元采样 Beta 权重，更新策略后使用新均值训练学生 |
| v3_2、v3_3 | 分别加载 qformer_policy_v2 和 qformer_policy_v3 的策略网络 |
| v3_4 | 在虚拟更新的 WER 奖励上加入 AdaKD 奖励 |
| v3_5 | 在 AdaKD 先验的 logit 上学习残差 |
| v3_encoder | 对编码器时间片段分配权重，另有 train_grpo_encoder_distil.py 入口 |
| v4 | 每条语音一个动作，广播到该句的有效位置 |

v3_4 和 v3_5 的阈值见 [AdaKD](README_ada_kd.md)。完整续训使用 `--resume_from_checkpoint` 指向数字检查点，保持进程数和策略配置一致。仅初始化策略时使用 `--qformer_model`。
