# Canary fine-tuning and distillation

Install the dependencies with `python -m pip install -r requirements.txt`. Put one JSON object per line in `dataset/train.json` and `dataset/dev.json`.

```json
{"audio_filepath":"clips/example.wav","text":"Good morning.","duration":1.8,"source_lang":"en"}
```

Run `python train.py --train_data dataset/train.json --test_data dataset/dev.json --output_dir output/asr` for supervised training. For distillation, use `python train_distil.py --train_data dataset/train.json --test_data dataset/dev.json --output_dir output/kd --lambda 0.5 --temperature 1.5`.

The student is nvidia/canary-180m-flash. Its NeMo archive is converted in memory. The teacher is nvidia/canary-1b-v2. They use different tokenizers, so KL compares first-character distributions at matching transcript prefixes. The student supports English, German, Spanish and French.

Evaluate with `python evaluation.py --model_path output/kd/checkpoint-final --test_data dataset/dev.json --metric wer`. Run the offline integration suite with `python -m unittest discover -s tests`. See the [entry point table](README.md) for policy training and data preparation.
