"""统计evaluation.py输出的JSONL结果文件的WER。

用法：
    python compute_wer.py results/results_distil/canary-180m-flash.jsonl
    python compute_wer.py results/*/canary-180m-flash.jsonl
    python compute_wer.py results/results_distil/canary-180m-flash.jsonl --output per_sample_wer.jsonl
"""
import argparse
import json


def align_counts(ref, hyp):
    """返回 (替换, 删除, 插入) 数量，基于词级编辑距离。"""
    # dp[j] = (总错误, 替换, 删除, 插入)
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
                continue
            sub, dele, ins = prev[j - 1], prev[j], cur[j - 1]
            cur.append(min(
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
            ))
        prev = cur
    return prev[-1][1:]


def compute_file(path, output_file=None):
    total_s = total_d = total_i = total_n = 0
    num_sents = num_err_sents = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            ref = item["decoded_labels"].split()
            hyp = item["decoded_preds"].split()
            s, d, i = align_counts(ref, hyp)
            total_s, total_d, total_i, total_n = total_s + s, total_d + d, total_i + i, total_n + len(ref)
            num_sents += 1
            num_err_sents += int(s + d + i > 0)
            if output_file is not None:
                errors = s + d + i
                output_file.write(json.dumps({
                    "file": path,
                    "wer": errors / len(ref) if ref else float(errors > 0),
                    "sub": s, "del": d, "ins": i, "ref_words": len(ref),
                    "decoded_preds": item["decoded_preds"],
                    "decoded_labels": item["decoded_labels"],
                }, ensure_ascii=False) + "\n")
    errors = total_s + total_d + total_i
    return {
        "wer": errors / total_n if total_n else 0.0,
        "sub": total_s, "del": total_d, "ins": total_i, "ref_words": total_n,
        "sents": num_sents, "ser": num_err_sents / num_sents if num_sents else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jsonl", nargs="+", help="evaluation.py保存的JSONL结果文件，可传多个")
    parser.add_argument("--output", default=None, help="可选：逐句WER保存路径(JSONL)")
    args = parser.parse_args()

    output_file = open(args.output, "w", encoding="utf-8") if args.output else None
    try:
        print(f"{'WER(%)':>8} {'SUB':>7} {'DEL':>7} {'INS':>7} {'N':>8} {'SENTS':>6} {'SER(%)':>7}  FILE")
        for path in args.jsonl:
            r = compute_file(path, output_file)
            print(f"{r['wer'] * 100:8.2f} {r['sub']:7d} {r['del']:7d} {r['ins']:7d} {r['ref_words']:8d} "
                  f"{r['sents']:6d} {r['ser'] * 100:7.2f}  {path}")
    finally:
        if output_file is not None:
            output_file.close()


if __name__ == "__main__":
    main()
