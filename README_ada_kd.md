# AdaKD

先执行 `bash scripts/compute_teacher_loss.sh`。检查训练集路径和输出 JSON 中的 `teacher_loss_threshold`，再执行 `bash scripts/train_ada_kd.sh`。自定义清单可直接调用 `python train_ada_kd.py --train_data dataset/train.json --teacher_loss_threshold 1.0`，将示例阈值替换为相同训练集测出的值。

统计脚本使用有效教师词元数加权。训练时对每条样本计算教师平均交叉熵 x，蒸馏权重为 exp(−exp(k(x−t)/2))。k 由优化器步数决定，从正数下降到负数。已对齐的位置混合 CE 和 KL，其余有效标签保留 CE。验证使用固定权重以便跨步比较。
