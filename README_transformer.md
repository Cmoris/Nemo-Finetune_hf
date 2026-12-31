# 声学 Transformer 基线

运行 `python train.py --architecture transformer --train_data dataset/train.json --test_data dataset/dev.json --output_dir output/transformer`。多卡预设见 [train_transformer.sh](scripts/train_transformer.sh)。

该实验从随机权重训练独立编码器和解码器，采用 Flash 分词器和 128 通道对数梅尔特征。输入音频统一转为 16 kHz。比较预训练 Flash 时应保持训练集、验证集、解码预算和文本归一化相同。
