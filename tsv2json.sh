#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

data_dir="${DATA_DIR:-dataset/CommonVoice/en}"
output_dir="${OUTPUT_DIR:-dataset}"

# 分别转换 train/dev/test，重复运行覆盖对应 JSONL 文件。
for split in train dev test; do
    python tsv2json.py \
        --input "${data_dir}/${split}.tsv" \
        --durations "${data_dir}/clip_durations.tsv" \
        --audio_root "${data_dir}/clips" \
        --output "${output_dir}/${split}set/CommonVoice/${split}.json" \
        --language en
done
