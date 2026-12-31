"""Run with python -m tests.inspect_canary_padding --data dataset/test.json."""
import argparse
import json
from pathlib import Path

import numpy as np
from canary import STUDENT, load_tokenizer
from utils.canary_batch import CanaryCollator
from utils.reader import CustomDataset


def inspect(samples, tokenizer, directory, plot=False):
    directory.mkdir(parents=True, exist_ok=True)
    batch = CanaryCollator(tokenizer)(samples)
    arrays = {k: v.cpu().numpy() for k, v in batch.items() if hasattr(v, "cpu")}
    np.savez_compressed(directory / "batch.npz", **arrays)
    lengths = arrays["attention_mask"].sum(1)
    records = [dict(samples=len(wave), language=lang, frames=int(lengths[i]),
                    padded_frames=int(arrays["attention_mask"].shape[1] - lengths[i]),
                    targets=int((arrays["labels"][i] != -100).sum()))
               for i, (wave, _, lang) in enumerate(samples)]
    (directory / "samples.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    if plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(samples), 1, squeeze=False, figsize=(10, 3 * len(samples)))
        for i, ax in enumerate(axes[:, 0]):
            ax.imshow(arrays["input_features"][i].T, origin="lower", aspect="auto")
            ax.axvline(lengths[i] - .5, color="red")
            ax.set_title(f"Sample {i} / {lengths[i]} valid frames")
        fig.tight_layout()
        fig.savefig(directory / "padding.png")
        plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--student_model", default=STUDENT)
    parser.add_argument("--output", type=Path, default=Path("padding_output"))
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    dataset = CustomDataset(args.data, language="en")
    if args.count < 1 or not len(dataset):
        parser.error("Need at least one valid sample")
    print(inspect([dataset[i] for i in range(min(len(dataset), args.count))],
                  load_tokenizer(args.student_model, False), args.output, args.plot))


if __name__ == "__main__":
    main()
