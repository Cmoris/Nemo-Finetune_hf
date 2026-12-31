"""Load NVIDIA Flash into Transformers Canary, including its language-specific vocabularies."""
import json
import tarfile
from pathlib import Path

import sentencepiece as spm
import torch
import yaml
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import CanaryConfig, CanaryForConditionalGeneration, ParakeetFeatureExtractor

STUDENT = "nvidia/canary-180m-flash"
TEACHER = "nvidia/canary-1b-v2"


class FlashTokenizer:
    def __init__(self, models):
        self.models = models
        self.offsets = {}
        self.pieces = []
        for lang, tokenizer in models.items():
            self.offsets[lang] = len(self.pieces)
            self.pieces.extend(tokenizer.id_to_piece(i) for i in range(len(tokenizer)))
        self.special = models["spl_tokens"]
        self.pad_id = self.special.piece_to_id("<pad>")
        self.eos_id = self.special.piece_to_id("<|endoftext|>")

    def prompt(self, lang, punctuation=True, target=None):
        if lang not in self.models or lang == "spl_tokens":
            raise ValueError(f"Flash ASR 仅支持 en/de/es/fr，收到 {lang!r}")
        target = target or lang
        if target not in self.models or target == "spl_tokens":
            raise ValueError(f"Flash ASR target must be en/de/es/fr: {target!r}")
        if target != lang and "en" not in (target, lang):
            raise ValueError("Flash translation requires English as the source or target")
        slots = ["startofcontext", "startoftranscript", "emo:undefined", lang, target,
                 "pnc" if punctuation else "nopnc", "noitn", "notimestamp", "nodiarize"]
        ids = [self.special.piece_to_id(f"<|{slot}|>") for slot in slots]
        if self.special.unk_id() in ids:
            raise ValueError("缺少 Canary 2 任务标记")
        return ids

    def encode(self, text, lang):
        return [self.offsets[lang] + i for i in self.models[lang].encode(text)]

    def decode(self, ids, lang):
        offset = self.offsets[lang]
        tok = self.models[lang]
        return tok.decode([i - offset for i in ids if offset <= i < offset + len(tok)])

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        for lang, model in self.models.items():
            (path / f"{lang}.model").write_bytes(model.serialized_model_proto())
        (path / "languages.json").write_text(json.dumps(list(self.models)), encoding="utf8")


class FlashCanary(CanaryForConditionalGeneration):
    """Flash has a 512 -> 1024 projection and interleaved sine/cosine positions."""
    def __init__(self, config):
        super().__init__(config)
        encoder = self.model.encoder
        encoder.projection = nn.Linear(config.encoder_config.hidden_size, config.decoder_config.hidden_size)
        encoder.register_forward_hook(project_encoder)
        # HF regenerates this non-persistent buffer on reload. Reorder the lookup result.
        self.model.decoder.pos_emb.register_forward_hook(interleave_positions)


def interleave_positions(module, inputs, output):
    return torch.stack(output.chunk(2, dim=-1), dim=-1).flatten(-2)


def project_encoder(encoder, inputs, output):
    output.last_hidden_state = encoder.projection(output.last_hidden_state)
    return output


def hf_name(name):
    for old, new in [
        ("encoder.", "model.encoder."),
        ("encoder_decoder_proj.", "model.encoder.projection."),
        ("pre_encode.conv.", "subsampling.layers."),
        ("pre_encode.out.", "subsampling.linear."),
        ("conv.batch_norm.", "conv.norm."),
        ("pos_bias_", "bias_"),
        ("linear_pos.", "relative_k_proj."),
        ("linear_q.", "q_proj."), ("linear_k.", "k_proj."),
        ("linear_v.", "v_proj."), ("linear_out.", "o_proj."),
        ("transf_decoder._embedding.token_embedding.", "model.decoder.embed_tokens."),
        ("transf_decoder._embedding.layer_norm.", "model.decoder.embedding_layernorm."),
        ("transf_decoder._decoder.final_layer_norm.", "model.decoder.norm."),
        ("transf_decoder._decoder.layers.", "model.decoder.layers."),
        ("layer_norm_1.", "input_layernorm."), ("layer_norm_2.", "post_attention_layernorm."),
        ("layer_norm_3.", "final_layernorm."),
        ("first_sub_layer.", "self_attn."), ("second_sub_layer.", "encoder_attn."),
        ("query_net.", "q_proj."), ("key_net.", "k_proj."), ("value_net.", "v_proj."),
        ("out_projection.", "o_proj."), ("third_sub_layer.dense_in.", "mlp.fc1."),
        ("third_sub_layer.dense_out.", "mlp.fc2."), ("log_softmax.mlp.layer0.", "proj_out."),
    ]:
        name = name.replace(old, new)
    return name


def load_tokenizer(source=STUDENT, local_files_only=False):
    path = Path(source)
    if path.is_dir():
        langs = json.loads((path / "languages.json").read_text(encoding="utf8"))
        return FlashTokenizer({k: spm.SentencePieceProcessor(model_proto=(path / f"{k}.model").read_bytes())
                               for k in langs})
    if not path.is_file():
        path = hf_hub_download(source, "canary-180m-flash.nemo", local_files_only=local_files_only)
    with tarfile.open(path) as archive:
        config = yaml.safe_load(archive.extractfile("./model_config.yaml"))
        return archive_tokenizer(archive, config)


def archive_tokenizer(archive, config):
    return FlashTokenizer({
        lang: spm.SentencePieceProcessor(model_proto=archive.extractfile(
            "./" + info["model_path"].removeprefix("nemo:")).read())
        for lang, info in config["tokenizer"]["langs"].items()
    })


def load_flash(source=STUDENT, local_files_only=False):
    path = Path(source)
    if (path / "adapter_config.json").is_file():
        from peft import PeftModel

        adapter = json.loads((path / "adapter_config.json").read_text(encoding="utf8"))
        model, tokenizer = load_flash(adapter.get("base_model_name_or_path") or STUDENT, local_files_only)
        return PeftModel.from_pretrained(model, path).merge_and_unload(), tokenizer
    if path.is_dir():
        tokenizer = load_tokenizer(path)
        return FlashCanary.from_pretrained(path), tokenizer
    if not path.is_file():
        path = hf_hub_download(source, "canary-180m-flash.nemo", local_files_only=local_files_only)

    with tarfile.open(path) as archive:
        def read(name):
            return archive.extractfile("./" + name.removeprefix("nemo:")).read()

        cfg = yaml.safe_load(read("model_config.yaml"))
        tokenizer = archive_tokenizer(archive, cfg)
        weights = torch.load(archive.extractfile("./model_weights.ckpt"), map_location="cpu", weights_only=True)

    enc = cfg["encoder"]
    dec = cfg["transf_decoder"]["config_dict"]
    vocab = len(tokenizer.pieces)
    config = CanaryConfig(
        vocab_size=vocab,
        encoder_config=dict(model_type="parakeet_encoder", num_mel_bins=enc["feat_in"],
                            hidden_size=enc["d_model"], num_hidden_layers=enc["n_layers"],
                            intermediate_size=enc["d_model"] * enc["ff_expansion_factor"],
                            num_attention_heads=enc["n_heads"], scale_input=enc["xscaling"],
                            layerdrop=0.0, conv_kernel_size=enc["conv_kernel_size"]),
        decoder_config=dict(vocab_size=vocab, hidden_size=dec["hidden_size"],
                            num_hidden_layers=dec["num_layers"], intermediate_size=dec["inner_size"],
                            num_attention_heads=dec["num_attention_heads"], hidden_act=dec["hidden_act"],
                            attention_dropout=dec["attn_score_dropout"]),
    )
    model = FlashCanary(config)
    weights.pop("preprocessor.featurizer.window")
    weights.pop("preprocessor.featurizer.fb")
    positions = weights.pop("transf_decoder._embedding.position_embedding.pos_enc")
    positions_hf = model.model.decoder.pos_emb(torch.arange(len(positions)))
    torch.testing.assert_close(positions_hf, positions, atol=1e-5, rtol=1e-4)
    model.load_state_dict({hf_name(k): v for k, v in weights.items()}, strict=True)
    return model, tokenizer


def feature_extractor():
    return ParakeetFeatureExtractor(feature_size=128, sampling_rate=16000)
