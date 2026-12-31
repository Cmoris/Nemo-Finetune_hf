# RAD 蒸馏

先用 `python train_rad.py --train_data dataset/train.json --rad_variant simple --num_generations 2 --max_steps 1` 验证采样，再使用 [完整预设](scripts/train_rad.sh) 运行 `--rad_variant rad`。

固定采样温度、生成上限和每条语音的候选数。比较两种模式的验证 WER、训练峰值显存与每步耗时。完整模式涉及虚拟参数更新和导数计算，首次运行建议每卡只放一条语音。
