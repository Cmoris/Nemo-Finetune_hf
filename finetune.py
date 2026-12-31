"""Supervised Canary Flash training with optional LoRA/AdaLoRA."""
from train import parse_args as asr_args, main as run


def parse_args(argv=None):
    return asr_args(argv)


def main(argv=None):
    run(args=parse_args(argv))


if __name__ == "__main__":
    main()
