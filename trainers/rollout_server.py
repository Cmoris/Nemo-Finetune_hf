"""Canary HTTP rollout worker. Run with python -m trainers.rollout_server."""
import argparse
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from canary import STUDENT, load_flash
from trainers.rollout_engine import TorchRolloutEngine


class SampleRequest(BaseModel):
    input_features: list
    attention_mask: list
    prompt: list
    num_generations: int = Field(ge=1)
    max_new_tokens: int = Field(gt=0, le=1015)
    temperature: float = Field(gt=0)


def create_app(source, directory, device):
    app = FastAPI()
    root = Path(directory).resolve()
    lock = threading.Lock()

    def load(checkpoint):
        model, tokenizer = load_flash(checkpoint, local_files_only=True)
        return TorchRolloutEngine(model.to(device).eval(), tokenizer, device)

    engine = load(source)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/flush_cache")
    def flush():
        with lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"ok": True}

    @app.post("/update_policy")
    def update(data: dict):
        nonlocal engine
        folder = (root / str(data["checkpoint"])).resolve()
        if folder.parent != root or not (folder / "languages.json").is_file():
            raise HTTPException(400, "Expected a shared Flash checkpoint")
        with lock:
            engine = load(folder)
        return {"ok": True}

    @app.post("/rollout")
    def rollout(request: SampleRequest):
        batch = {"input_features": torch.tensor(request.input_features, dtype=torch.float32),
                 "attention_mask": torch.tensor(request.attention_mask, dtype=torch.long),
                 "prompt": torch.tensor(request.prompt, dtype=torch.long)}
        with lock:
            result = engine.rollout(batch, request.num_generations, request.max_new_tokens, request.temperature)
        return {"output_ids": result.output_ids.tolist(), "per_token_logps": result.per_token_logps.tolist()}

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student_model", default=STUDENT)
    parser.add_argument("--shared_ckpt_path", default="output/rollout")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=8998)
    args = parser.parse_args()
    uvicorn.run(create_app(args.student_model, args.shared_ckpt_path, args.device),
                host="127.0.0.1", port=args.port)
