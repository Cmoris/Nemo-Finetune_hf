"""Construct two small real Transformers Canary models with different tokenizers, offline."""
import io
from pathlib import Path
import json

import numpy as np
import sentencepiece as spm
import soundfile as sf
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import CanaryConfig, CanaryForConditionalGeneration, CanaryProcessor, PreTrainedTokenizerFast

from canary import FlashCanary, FlashTokenizer, feature_extractor


def fixture_config(vocab_size, encoder_width=32, decoder_width=64):
    return CanaryConfig(
        vocab_size=vocab_size,
        encoder_config=dict(model_type="parakeet_encoder", num_mel_bins=128, num_hidden_layers=1,
                            hidden_size=encoder_width, intermediate_size=64, num_attention_heads=8,
                            subsampling_conv_channels=8),
        decoder_config=dict(vocab_size=vocab_size, hidden_size=decoder_width, intermediate_size=128,
                            num_hidden_layers=1, num_attention_heads=8, max_position_embeddings=80),
    )


def sentencepiece(symbols):
    data = io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(["Hi there.", "Guten Tag!", "sample text"]),
                                  model_writer=data, vocab_size=60, hard_vocab_limit=False, model_type="bpe",
                                  pad_id=2, bos_id=1, eos_id=-1, user_defined_symbols=symbols, minloglevel=2)
    return spm.SentencePieceProcessor(model_proto=data.getvalue())


def create_pair(directory):
    special = ["endoftext", "startoftranscript", "pnc", "nopnc", "startofcontext", "emo:undefined",
               "en", "de", "noitn", "notimestamp", "nodiarize"]
    symbols = ["<|" + word + "|>" for word in special]
    control = sentencepiece(symbols)
    tokenizer = FlashTokenizer(dict(spl_tokens=control, en=sentencepiece([]), de=sentencepiece([])))
    cfg = fixture_config(len(tokenizer.pieces))
    cfg.decoder_start_token_id = tokenizer.prompt("en")[0]
    cfg.eos_token_id = cfg.decoder_config.eos_token_id = tokenizer.eos_id
    student = FlashCanary(cfg)
    student.save_pretrained(directory / "student")
    tokenizer.save_pretrained(directory / "student")

    vocabulary = ["<unk>", "<blank>", "<pad>", *symbols, "Hi", "there", ".", "Guten", "Tag", "!"]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocabulary)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    teacher_tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                               eos_token=symbols[0], unk_token="<unk>")
    teacher_tokenizer.add_special_tokens({"additional_special_tokens": symbols})
    template = """{% for msg in messages %}{% if msg.role=='user' %}{{'<|startofcontext|><|startoftranscript|><|emo:undefined|><|' ~ msg.content[1].source_language ~ '|><|' ~ msg.content[1].target_language ~ '|><|pnc|><|noitn|><|notimestamp|><|nodiarize|>'}}{% else %}{{msg.content ~ '<|endoftext|>'}}{% endif %}{% endfor %}"""
    processor = CanaryProcessor(feature_extractor=feature_extractor(), tokenizer=teacher_tokenizer,
                                chat_template=template)
    teacher = CanaryForConditionalGeneration(fixture_config(len(teacher_tokenizer), 64, 64))
    teacher.save_pretrained(directory / "teacher")
    processor.save_pretrained(directory / "teacher")
    for split in ["train", "reward", "test"]:
        wave = directory / (split + ".wav")
        sf.write(wave, np.random.default_rng(42).normal(0, 0.1, 16000).astype("float32"), 16000)
        records = [dict(audio_filepath=wave.name, offset=0, duration=duration, source_lang=lang, text=text)
                   for text, lang, duration in [("Hi there.", "en", 1.0), ("Guten Tag!", "de", 0.7)]]
        (directory / f"{split}.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf8")
    return student, teacher, tokenizer, processor
