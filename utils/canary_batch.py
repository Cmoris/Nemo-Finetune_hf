"""ASR teacher forcing for Flash and the Transformers Canary chat template."""
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from canary import feature_extractor

LANGUAGES = {"english": "en", "german": "de", "french": "fr", "spanish": "es"}


def language_code(value):
    value = value.lower().strip().replace("_", "-")
    return LANGUAGES.get(value, value.split("-")[0])


def teacher_batch(processor, waves, texts, languages, punctuation, targets=None):
    conversations = []
    for wave, text, lang, target in zip(waves, texts, languages, targets or languages, strict=True):
        content = [
            {"type": "audio", "audio": wave},
            {"type": "text", "source_language": lang, "target_language": target,
             "punctuation": punctuation},
        ]
        conversations.append([{"role": "user", "content": content},
                              {"role": "assistant", "content": text}])
    return processor.apply_chat_template(
        conversations, tokenize=True, return_dict=True,
        processor_kwargs={"output_labels": True, "padding": True},
    )


def common_positions(student, teacher, lang, student_ids, teacher_ids):
    """A logit is comparable only when both decoders have seen the same text."""
    prefixes = {student.decode(student_ids[:i], lang).strip(): i for i in range(len(student_ids) + 1)}
    target = {}
    for i in range(len(teacher_ids) + 1):
        text = teacher.decode(teacher_ids[:i], skip_special_tokens=True).strip()
        if text in prefixes:
            target[prefixes[text]] = i
    # A leading whitespace-only piece may decode to the empty string too.
    # The initial prediction must always be aligned, even on an empty rollout.
    pairs = [(0, 0)]
    pairs.extend((s, t) for s, t in target.items() if s and t)
    return pairs


@dataclass
class CanaryCollator:
    tokenizer: object
    teacher_processor: object = None
    punctuation: bool = True
    scratch: bool = False
    target_language: str | None = None

    def __post_init__(self):
        self.extractor = feature_extractor()

    def __call__(self, samples):
        waves, texts, languages = zip(*samples)
        if any(len(w) == 0 for w in waves) or any(not t.strip() for t in texts):
            raise ValueError("音频和文本不能为空")
        waves = list(waves)
        texts = [t.strip() for t in texts]
        languages = [language_code(lang) for lang in languages]
        targets = [language_code(self.target_language)] * len(languages) if self.target_language else languages
        decoder, labels, answers = [], [], []
        for text, source, lang in zip(texts, languages, targets, strict=True):
            prompt = self.tokenizer.prompt(source, self.punctuation, lang)
            ids = self.tokenizer.encode(text, lang)
            if len(prompt) + len(ids) > 1024:
                raise ValueError("Flash 解码长度超过 1024，请切分样本")
            answers.append(ids)
            decoder.append(torch.tensor(prompt + ids))
            # The final prompt position predicts the first transcript token.
            labels.append(torch.tensor([-100] * (len(prompt) - 1) + ids + [self.tokenizer.eos_id]))

        batch = dict(self.extractor(waves, sampling_rate=16000, padding=True, return_tensors="pt"))
        batch["decoder_input_ids"] = pad_sequence(decoder, batch_first=True, padding_value=self.tokenizer.pad_id)
        batch["labels"] = pad_sequence(labels, batch_first=True, padding_value=-100)
        batch["prompt"] = batch["decoder_input_ids"][:, :len(prompt)].clone()
        if self.scratch:
            batch["input_features"] = batch["input_features"].transpose(1, 2).contiguous()
        if self.teacher_processor is None:
            return batch

        teacher = teacher_batch(self.teacher_processor, waves, texts, languages, self.punctuation, targets)
        tok = self.teacher_processor.tokenizer
        eos = tok.convert_tokens_to_ids("<|endoftext|>")
        positions = []
        for row, (lang, ids, targets) in enumerate(zip(targets, answers, teacher["labels"])):
            # The Canary 2 prompt ends with the diarization control token.
            prompt_end = tok.convert_tokens_to_ids("<|nodiarize|>")
            prefix = (teacher["decoder_input_ids"][row] == prompt_end).nonzero()
            if not len(prefix):
                raise ValueError("教师缺少 Canary 2 提示词，请检查 chat_template 和 tokenizer")
            start = prefix[0].item()
            valid = targets[start:][targets[start:] != -100].tolist()
            if not valid or valid[-1] != eos:
                raise ValueError("教师标签缺少结束标记，请检查 output_labels 和 tokenizer")
            student_start = len(decoder[row]) - len(ids) - 1
            for s, t in common_positions(self.tokenizer, tok, lang, ids, valid[:-1]):
                positions.append((row, student_start + s, start + t))
        batch["teacher"] = {k: teacher[k] for k in ("input_features", "attention_mask", "decoder_input_ids", "labels")}
        batch["teacher"]["labels"][:, :start] = -100
        batch["positions"] = torch.tensor(positions, dtype=torch.long)
        return batch

def student_inputs(batch):
    return {k: batch[k] for k in ("input_features", "attention_mask", "decoder_input_ids", "labels") if k in batch}


def audio_inputs(batch):
    return {k: batch[k] for k in ("input_features", "attention_mask")}


def to_device(data, device):
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    return data.to(device)


def decode_rows(tokenizer, rows, prompts):
    languages = [tokenizer.special.id_to_piece(int(p[4]))[2:-2] for p in prompts.tolist()]
    return [tokenizer.decode(ids, lang) for ids, lang in zip(rows.tolist(), languages)]


def align_teacher(values, batch):
    row, student, teacher = batch["positions"].unbind(1)
    aligned = values.new_zeros(*batch["labels"].shape, values.shape[-1])
    aligned[row, student] = values[row, teacher]
    return aligned


def teacher_difficulty(output, batch):
    targets = batch["teacher"]["labels"]
    losses = torch.nn.functional.cross_entropy(output.logits.float().transpose(1, 2), targets, reduction="none")
    return losses.sum(-1) / targets.ne(-100).sum(-1).clamp_min(1)


def rollout_batch(inputs, sequences, tokenizer, processor):
    """Retokenize sampled Flash transcripts for the teacher, preserving per-row prompts."""
    prompts = inputs["prompt"]
    lengths = prompts.size(1)
    labels = sequences[:, 1:].clone()
    labels[:, :lengths - 1] = -100
    labels[labels == tokenizer.pad_id] = -100
    eos = labels.eq(tokenizer.eos_id)
    labels[(eos.cumsum(1) - eos.long()) > 0] = -100
    batch = dict(audio_inputs(inputs), prompt=prompts, decoder_input_ids=sequences[:, :-1], labels=labels)
    if processor is None:
        return batch
    tok = processor.tokenizer
    answers = sequences[:, lengths:].tolist()
    teacher_ids, positions = [], []
    for row, (tokens, prompt) in enumerate(zip(answers, prompts.tolist())):
        source = tokenizer.special.id_to_piece(prompt[3])[2:-2]
        lang = tokenizer.special.id_to_piece(prompt[4])[2:-2]
        if tokenizer.eos_id in tokens:
            tokens = tokens[:tokens.index(tokenizer.eos_id)]
        tokens = [i for i in tokens if i != tokenizer.pad_id]
        text = tokenizer.decode(tokens, lang)
        template = [{"role":"user","content":[{"type":"audio"},{"type":"text","source_language":source,
                     "target_language":lang,"punctuation":prompt[5] == tokenizer.prompt(lang)[5]}]}]
        prefix = processor.apply_chat_template(template, tokenize=False)
        if isinstance(prefix, list):
            prefix = prefix[0]
        encoded = tok(prefix + text + "<|endoftext|>", add_special_tokens=False)["input_ids"]
        start = encoded.index(tok.convert_tokens_to_ids("<|nodiarize|>"))
        teacher_ids.append(torch.tensor(encoded[:-1]))
        for s, t in common_positions(tokenizer, tok, lang, tokens, encoded[start+1:-1]):
            if s < len(tokens) or tokenizer.eos_id in answers[row]:
                positions.append((row, lengths - 1 + s, start + t))
    if not positions:
        raise ValueError("No aligned transcript positions in rollout")
    batch["teacher"] = dict(audio_inputs(inputs), decoder_input_ids=pad_sequence(
        teacher_ids, batch_first=True, padding_value=tok.pad_token_id).to(labels.device))
    batch["positions"] = torch.tensor(positions, device=labels.device)
    return batch
