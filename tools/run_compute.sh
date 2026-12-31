#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
audio="${1:?provide the audio file}"
model="${2:-nvidia/canary-180m-flash}"
python tools/compute_speed_tf.py --model_path "$model" --audio_path "$audio"
python tools/compute_speed_ct2.py --model_path "$model" --audio_path "$audio"
