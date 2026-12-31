"""对比 finetune 与 distil 两份逐句识别结果，抽样 WER 不同的句子（提升 / 降低）输出成 Markdown 便于人工检查。

输入为 evaluation 生成的逐行 JSONL（decoded_preds / decoded_labels / substitutions / deletions /
insertions / hits），两份文件需逐行对齐、标注一致。

用法：
    python tools/sample_wer_diff.py \
        --base results/results_finetune/canary-180m-flash.jsonl \
        --compare results/results_distil_lambda0.1/canary-180m-flash.jsonl \
        --output results/wer_diff_finetune_vs_distil_lambda0.1.md

输出中，ΔWER = WER_compare - WER_base；"提升"指 compare 比 base 错得少。
词级差异用 [-删除-] / {+插入+} 标出（相对于标注）。
"""

import argparse
import difflib
import json
import random
from pathlib import Path


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def errors(r):
    return r["substitutions"] + r["deletions"] + r["insertions"]


def ref_words(r):
    return r["substitutions"] + r["deletions"] + r["hits"]


def diff_words(ref, hyp):
    """以标注为基准标出预测的词级差异。"""
    ref, hyp = ref.split(), hyp.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_opcodes():
        if op == "equal":
            out.extend(ref[i1:i2])
            continue
        if i2 > i1:
            out.append("[-" + " ".join(ref[i1:i2]) + "-]")
        if j2 > j1:
            out.append("{+" + " ".join(hyp[j1:j2]) + "+}")
    return " ".join(out) if out else "(空)"


def render(case, base_name, compare_name):
    i, b, c = case["index"], case["base"], case["compare"]
    return "\n".join([
        f"### #{i}  ΔWER = {case['delta']:+.3f}  "
        f"(错误数 {errors(b)} → {errors(c)}，标注 {ref_words(b)} 词)",
        "",
        f"- **标注**：{b['decoded_labels']}",
        f"- **{base_name}**（WER {case['wer_base']:.3f}）：{diff_words(b['decoded_labels'], b['decoded_preds'])}",
        f"- **{compare_name}**（WER {case['wer_compare']:.3f}）：{diff_words(c['decoded_labels'], c['decoded_preds'])}",
        "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="results/results_finetune/canary-180m-flash.jsonl")
    parser.add_argument("--compare", default="results/results_distil_lambda0.1/canary-180m-flash.jsonl")
    parser.add_argument("--base_name", default="finetune")
    parser.add_argument("--compare_name", default="distil")
    parser.add_argument("--output", default="results/wer_diff_finetune_vs_distil.md")
    parser.add_argument("--num_samples", type=int, default=50, help="提升、降低各抽多少句")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base, compare = load(args.base), load(args.compare)
    if len(base) != len(compare):
        raise ValueError(f"行数不一致：{len(base)} vs {len(compare)}")
    for i, (b, c) in enumerate(zip(base, compare)):
        if b["decoded_labels"] != c["decoded_labels"]:
            raise ValueError(f"第 {i} 行标注不一致，两份结果未对齐")

    improved, degraded, same_wer_diff_text = [], [], 0
    for i, (b, c) in enumerate(zip(base, compare)):
        n = max(ref_words(b), 1)
        case = {"index": i, "base": b, "compare": c,
                "wer_base": errors(b) / n, "wer_compare": errors(c) / n}
        case["delta"] = case["wer_compare"] - case["wer_base"]
        if errors(c) < errors(b):
            improved.append(case)
        elif errors(c) > errors(b):
            degraded.append(case)
        elif b["decoded_preds"] != c["decoded_preds"]:
            same_wer_diff_text += 1

    rng = random.Random(args.seed)
    pick = lambda cases: sorted(rng.sample(cases, min(args.num_samples, len(cases))),
                                key=lambda x: x["delta"])
    total_ref = sum(ref_words(b) for b in base)
    corpus = lambda rows: sum(errors(r) for r in rows) / total_ref
    lines = [
        f"# WER 差异抽样：{args.base_name} vs {args.compare_name}",
        "",
        f"- base：`{args.base}`",
        f"- compare：`{args.compare}`",
        f"- 总句数 {len(base)}，标注总词数 {total_ref}",
        f"- corpus WER：{args.base_name} {corpus(base):.4f}，{args.compare_name} {corpus(compare):.4f}",
        f"- {args.compare_name} 提升 {len(improved)} 句（净减少 "
        f"{sum(errors(x['base']) - errors(x['compare']) for x in improved)} 个错误），"
        f"降低 {len(degraded)} 句（净增加 "
        f"{sum(errors(x['compare']) - errors(x['base']) for x in degraded)} 个错误），"
        f"错误数相同但文本不同 {same_wer_diff_text} 句",
        f"- 每类随机抽样 {args.num_samples} 句（seed={args.seed}），组内按 ΔWER 排序",
        "- 差异标记：`[-标注中有但预测缺失/被替换-]` `{+预测中多出/替换成的词+}`",
        "",
        f"## {args.compare_name} 提升（错误更少）",
        "",
        *[render(x, args.base_name, args.compare_name) for x in pick(improved)],
        f"## {args.compare_name} 降低（错误更多）",
        "",
        *[render(x, args.base_name, args.compare_name) for x in pick(degraded)],
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:9]))
    print(f"已保存：{output}")


if __name__ == "__main__":
    main()
