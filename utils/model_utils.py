import torch

import os
from typing import Any, Dict, List, Optional, Literal

IGNORE_TOKEN_ID = -100


def find_all_linear_names(use_8bit, model):
    cls = torch.nn.Linear
    if use_8bit:
        import bitsandbytes as bnb
        cls = bnb.nn.Linear8bitLt
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    target_modules = list(lora_module_names)
    return target_modules


def load_from_checkpoint(resume_from_checkpoint, model=None):
    if not resume_from_checkpoint or model is None:
        return model
    from pathlib import Path
    path = Path(resume_from_checkpoint)
    if (path / "adapter_config.json").is_file():
        from peft import PeftModel
        return PeftModel.from_pretrained(model, path, is_trainable=True)
    from canary import load_flash
    restored, _ = load_flash(path, True)
    model.load_state_dict(restored.state_dict(), strict=True)
    return model

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")

def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    if not output_dir or not os.path.isdir(output_dir):
        return None
    best_step = None
    best_path = None
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and (best_step is None or step > best_step):
            best_step = step
            best_path = path
    return best_path
