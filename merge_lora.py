"""Merge a Canary LoRA or AdaLoRA adapter into a standalone Flash checkpoint."""
import argparse
from pathlib import Path
from train import boolean
from canary import load_flash


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora_model", "--adapter_path", required=True)
    parser.add_argument("--base_model")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--local_files_only", type=boolean, default=False)
    args = parser.parse_args(argv)
    adapter = Path(args.lora_model)
    if not (adapter / "adapter_config.json").is_file():
        parser.error("Expected a PEFT adapter directory")
    if adapter.resolve() == Path(args.output_dir).resolve():
        parser.error("Write merged weights to a separate directory")
    if args.base_model:
        from peft import PeftModel
        model, tokenizer = load_flash(args.base_model, args.local_files_only)
        model = PeftModel.from_pretrained(model, adapter, local_files_only=args.local_files_only).merge_and_unload()
    else:
        model, tokenizer = load_flash(adapter, args.local_files_only)
    model.config.use_cache = True
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
