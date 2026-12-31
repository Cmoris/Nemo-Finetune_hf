"""Mix teacher-forced and on-policy character KL on the same audio."""
import argparse
from train_distil import main as train_main, parse_args as parse_distil_args
from train_onpolicy_distil import OnPolicyDistillationTrainer


class MixedDistillationTrainer(OnPolicyDistillationTrainer):
    def __init__(self, *args, on_policy_ratio=0.5, **kwargs):
        if not 0 <= on_policy_ratio <= 1:
            raise ValueError("on_policy_ratio must be in [0, 1]")
        super().__init__(*args, **kwargs)
        self.on_policy_ratio = on_policy_ratio


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on_policy_ratio", type=float, default=0.5,
                        help="KL 中 on-policy 的比例 [0, 1]；off-policy 比例为 1-ratio")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="学生在线采样的最大新 token 数，受师生位置上限约束")
    parser.add_argument("--generation_temperature", type=float, default=1.0,
                        help="学生采样温度，与 KL 的 --temperature 独立")
    args = parse_distil_args(argv, parser=parser)
    if not 0 <= args.on_policy_ratio <= 1:
        parser.error("on_policy_ratio 必须在 [0, 1] 内")
    if args.max_new_tokens <= 0 or not args.generation_temperature > 0:
        parser.error("max_new_tokens 和 generation_temperature 必须大于 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    train_main(args=args, trainer_class=MixedDistillationTrainer, trainer_kwargs={
        "on_policy_ratio": args.on_policy_ratio,
        "max_new_tokens": args.max_new_tokens,
        "generation_temperature": args.generation_temperature,
    })


if __name__ == "__main__":
    main()
