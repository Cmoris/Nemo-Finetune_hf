import argparse
import csv
import json
import math
from pathlib import Path


DEFAULT_INPUT = Path("dataset/CommonVoice/en/train.tsv")


def read_tsv(file, required_columns):
    # Common Voice 的转写文本按原样读取，不把文本内的引号当作 CSV 引号。
    reader = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
    missing = set(required_columns) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{file.name}: 缺少字段 {sorted(missing)}")
    return reader


def convert_tsv_file(
    input_tsv,
    output_jsonl,
    durations_tsv=None,
    language="en",
    audio_root=None,
    check_audio=False,
):
    """按 path / clip 关联 Common Voice TSV，时长由毫秒转换为秒。"""
    input_tsv = Path(input_tsv)
    durations_tsv = (
        Path(durations_tsv)
        if durations_tsv is not None
        else input_tsv.parent / "clip_durations.tsv"
    )
    audio_root = (
        Path(audio_root) if audio_root is not None else input_tsv.parent / "clips"
    ).resolve()
    output_jsonl = Path(output_jsonl)

    if output_jsonl.resolve() in {input_tsv.resolve(), durations_tsv.resolve()}:
        raise ValueError("输出文件不能覆盖输入 TSV")

    durations = {}
    with durations_tsv.open("r", encoding="utf-8-sig", newline="") as fin:
        for line_number, row in enumerate(
            read_tsv(fin, ["clip", "duration[ms]"]), start=2
        ):
            clip = row["clip"]
            duration = float(row["duration[ms]"]) / 1000
            if not clip or not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"{durations_tsv}:{line_number}: 无效的音频或时长")
            if clip in durations and durations[clip] != duration:
                raise ValueError(f"{durations_tsv}:{line_number}: 重复音频时长不一致: {clip}")
            durations[clip] = duration

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    success = 0
    with input_tsv.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = read_tsv(fin, ["path", "sentence"])
        with output_jsonl.open("w", encoding="utf-8") as fout:
            for line_number, row in enumerate(reader, start=2):
                clip = row["path"]
                if not clip or row["sentence"] is None:
                    raise ValueError(f"{input_tsv}:{line_number}: 缺少音频路径或文本")
                if clip not in durations:
                    raise ValueError(f"{input_tsv}:{line_number}: 找不到音频时长: {clip}")
                audio_path = audio_root / clip
                if check_audio and not audio_path.is_file():
                    raise FileNotFoundError(f"{input_tsv}:{line_number}: {audio_path}")
                data = {
                    "audio": {"path": str(audio_path)},
                    "sentence": row["sentence"],
                    "duration": durations[clip],
                }
                if language is not None:
                    data["language"] = language
                fout.write(json.dumps(data, ensure_ascii=False) + "\n")
                success += 1

    print(f"输入 TSV : {input_tsv}")
    print(f"时长 TSV : {durations_tsv}")
    print(f"输出 JSONL: {output_jsonl}")
    print(f"成功      : {success}")


def main():
    parser = argparse.ArgumentParser(
        description="将 Common Voice 文本和时长 TSV 转换为 Canary CustomDataset JSONL"
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="文本 TSV 文件")
    parser.add_argument(
        "--durations", default=None, help="时长 TSV；默认使用输入目录的 clip_durations.tsv"
    )
    parser.add_argument(
        "--output", default="dataset/commonvoice_train.json", help="输出 JSONL 文件（覆盖）"
    )
    parser.add_argument("--language", default="en", help="语言，例如 en / zh / ja")
    parser.add_argument(
        "--audio_root", default=None, help="音频目录；默认使用输入目录的 clips"
    )
    parser.add_argument("--check_audio", action="store_true", help="检查音频文件是否存在")
    args = parser.parse_args()
    convert_tsv_file(
        args.input,
        args.output,
        durations_tsv=args.durations,
        language=args.language,
        audio_root=args.audio_root,
        check_audio=args.check_audio,
    )


if __name__ == "__main__":
    main()
