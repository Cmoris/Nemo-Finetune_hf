import argparse
import json
import os
import tempfile

import jiwer


def get_word_error_counts(reference, prediction):
    """兼容 jiwer 新旧版本，返回替换、删除、插入、正确词数。"""
    if not reference.split():
        return 0, 0, len(prediction.split()), 0
    if hasattr(jiwer, "process_words"):
        result = jiwer.process_words(reference, prediction)
        return (
            int(result.substitutions),
            int(result.deletions),
            int(result.insertions),
            int(result.hits),
        )

    result = jiwer.compute_measures(reference, prediction)
    return (
        int(result["substitutions"]),
        int(result["deletions"]),
        int(result["insertions"]),
        int(result["hits"]),
    )


def main():
    parser = argparse.ArgumentParser(description="重新读取 evaluation.py 的 JSONL 结果，并在最后一行添加 WER 汇总。")
    parser.add_argument("jsonl", help="evaluation.py 保存的 JSONL 文件")
    parser.add_argument("--output", default=None, help="输出文件；默认覆盖原文件")
    args = parser.parse_args()

    output_path = args.output or args.jsonl
    rows = []

    with open(args.jsonl, "r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            if "decoded_preds" not in item or "decoded_labels" not in item:
                raise ValueError("JSONL 行缺少 decoded_preds 或 decoded_labels 字段")
            rows.append(item)

    if not rows:
        raise ValueError("JSONL 文件中没有有效结果")

    total_substitutions = 0
    total_deletions = 0
    total_insertions = 0
    total_hits = 0

    for item in rows:
        substitutions, deletions, insertions, hits = get_word_error_counts(
            item["decoded_labels"], item["decoded_preds"]
        )
        item["substitutions"] = substitutions
        item["deletions"] = deletions
        item["insertions"] = insertions
        item["hits"] = hits

        total_substitutions += substitutions
        total_deletions += deletions
        total_insertions += insertions
        total_hits += hits

    reference_words = total_substitutions + total_deletions + total_hits
    total_errors = total_substitutions + total_deletions + total_insertions
    wer = total_errors / reference_words if reference_words else 0.0

    summary = {
        "wer": wer,
        "reference_words": reference_words,
        "I": total_insertions,
        "D": total_deletions,
        "S": total_substitutions,
    }

    rows[-1].update(summary)

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".wer_result_", suffix=".jsonl", dir=output_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            for item in rows:
                target.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(temp_path, output_path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

    print(f"已处理 {len(rows)} 行：{output_path}")
    print(
        f"WER={wer:.5f}，S={total_substitutions}，"
        f"D={total_deletions}，I={total_insertions}"
    )


if __name__ == "__main__":
    main()
