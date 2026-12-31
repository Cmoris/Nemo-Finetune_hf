"""Shared Canary loader for Trainer and look-ahead experiments."""
import torch
from transformers import CanaryForConditionalGeneration, CanaryProcessor
from canary import STUDENT, TEACHER, load_flash, load_tokenizer
from pathlib import Path


def load_student(args):
    name = getattr(args, "student_model", None) or STUDENT
    offline = getattr(args, "local_files_only", False)
    if getattr(args, "architecture", "canary") == "transformer":
        from model.transformer import ASRTransformerConfig, ASRTransformerForConditionalGeneration
        if args.resume_from_checkpoint:
            name = args.resume_from_checkpoint
        if (Path(name) / "config.json").exists() and "asr_transformer" in (Path(name) / "config.json").read_text():
            student = ASRTransformerForConditionalGeneration.from_pretrained(name)
            tokenizer = load_tokenizer(name)
        else:
            tokenizer = load_tokenizer(args.processor_name or name, offline)
            fields = ("d_model", "num_mel_bins", "encoder_layers", "decoder_layers", "encoder_attention_heads",
                      "decoder_attention_heads", "encoder_ffn_dim", "decoder_ffn_dim", "max_source_positions",
                      "max_target_positions", "dropout")
            config = ASRTransformerConfig(vocab_size=len(tokenizer.pieces), **{k: getattr(args, k) for k in fields})
            student = ASRTransformerForConditionalGeneration(config)
    else:
        student, tokenizer = load_flash(name, offline)
        if getattr(args, "from_scratch", False):
            student = type(student)(student.config)
    if getattr(args, "use_8bit", False):
        if not torch.cuda.is_available():
            raise ValueError("8-bit LoRA training requires CUDA and bitsandbytes")
        import bitsandbytes as bnb
        from peft import prepare_model_for_kbit_training
        for parent in student.modules():
            for key, layer in list(parent.named_children()):
                if isinstance(layer, torch.nn.Linear) and key in ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"):
                    packed = bnb.nn.Linear8bitLt(layer.in_features, layer.out_features,
                                                 bias=layer.bias is not None, has_fp16_weights=False)
                    packed.load_state_dict(layer.state_dict())
                    setattr(parent, key, packed)
        student.is_loaded_in_8bit = True
        student = prepare_model_for_kbit_training(student, use_gradient_checkpointing=args.gradient_checkpointing)
    if getattr(args, "initial_adapter", None):
        from peft import PeftModel
        student = PeftModel.from_pretrained(student, args.initial_adapter, is_trainable=args.lora_enable)
        if not args.lora_enable:
            student = student.merge_and_unload()
    elif getattr(args, "lora_enable", False):
        from peft import AdaLoraConfig, LoraConfig, get_peft_model
        targets = r"model\.decoder\..*\.(q_proj|v_proj)" if args.freeze_encoder else ["q_proj", "v_proj"]
        if args.use_adalora:
            if args.max_steps <= 0:
                raise ValueError("AdaLoRA requires --max_steps for the rank schedule")
            config = AdaLoraConfig(init_r=args.lora_rank, target_r=max(1, args.lora_rank // 2),
                                   total_step=args.max_steps, target_modules=targets, lora_alpha=args.lora_alpha)
        else:
            config = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, target_modules=targets)
        student = get_peft_model(student, config)
        student.peft_config["default"].base_model_name_or_path = str(name)
        student.print_trainable_parameters()
    if getattr(args, "freeze_encoder", False):
        (student.model.encoder if hasattr(student, "model") else student.encoder).requires_grad_(False)
    student.config.use_cache = False
    return student, tokenizer


def load_teacher(args):
    name = getattr(args, "teacher_model", TEACHER)
    offline = getattr(args, "local_files_only", False)
    processor = CanaryProcessor.from_pretrained(name, local_files_only=offline)
    dtype = torch.bfloat16 if getattr(args, "bf16", False) else (
        torch.float16 if getattr(args, "fp16", False) else torch.float32)
    teacher = CanaryForConditionalGeneration.from_pretrained(name, dtype=dtype, local_files_only=offline)
    if getattr(args, "teacher_adapter", None):
        from peft import PeftModel
        teacher = PeftModel.from_pretrained(teacher, args.teacher_adapter).merge_and_unload()
    teacher.config.use_cache = False
    return teacher.eval().requires_grad_(False), processor


def load_pair(args):
    """Load the student checkpoint separately from policy and optimizer state."""
    teacher, processor = load_teacher(args)
    source = getattr(args, "resume_from_checkpoint", None) or args.student_model or STUDENT
    student, tokenizer = load_flash(source, args.local_files_only)
    student.config.use_cache = False
    return student, teacher, tokenizer, processor


class ASR:
    """Batched transcription using Flash (including adapters) or native HF Canary v2."""
    def __init__(self, args):
        from canary import feature_extractor

        self.args = args
        requested = getattr(args, "device", "auto")
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() and getattr(args, "use_gpu", True) else "cpu"
        self.device = torch.device(requested)
        requested_dtype = getattr(args, "dtype", "auto")
        self.dtype = (torch.float16 if self.device.type == "cuda" else torch.float32) if requested_dtype == "auto" else getattr(torch, requested_dtype)
        source = getattr(args, "model_path", STUDENT)
        offline = getattr(args, "local_files_only", False)
        path = Path(source)
        adapter = getattr(args, "adapter_path", None)
        if getattr(args, "lora_enable", False) and getattr(args, "base_model", None):
            adapter, source = source, args.base_model
            path = Path(source)
        self.scratch = (path / "config.json").is_file() and "asr_transformer" in (path / "config.json").read_text()
        self.native = not self.scratch and (str(source) == TEACHER or (
            (path / "config.json").is_file() and not (path / "languages.json").is_file()
            and not (path / "adapter_config.json").is_file()))
        if self.native:
            self.processor = CanaryProcessor.from_pretrained(
                getattr(args, "processor_path", None) or source, local_files_only=offline)
            model = CanaryForConditionalGeneration.from_pretrained(source, local_files_only=offline, dtype=self.dtype)
        else:
            if self.scratch:
                from model.transformer import ASRTransformerForConditionalGeneration
                model = ASRTransformerForConditionalGeneration.from_pretrained(source)
                self.tokenizer = load_tokenizer(source)
            else:
                model, self.tokenizer = load_flash(source, offline)
            self.extractor = feature_extractor()
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter, local_files_only=offline).merge_and_unload()
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        if getattr(args, "int8", False):
            if self.device.type != "cpu" or self.dtype != torch.float32:
                raise ValueError("Dynamic INT8 requires --device cpu --dtype float32")
            self.model = torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        if getattr(args, "use_flash_attention_2", False):
            self.model.set_attn_implementation("flash_attention_2")
        elif getattr(args, "use_bettertransformer", False):
            self.model.set_attn_implementation("sdpa")
        if getattr(args, "use_compile", False):
            self.model.get_encoder().compile()
        self.assistant = None
        if getattr(args, "assistant_model_path", None):
            if self.native or self.scratch:
                raise ValueError("Assisted decoding requires two Flash checkpoints with matching tokenizers")
            assistant, tok = load_flash(args.assistant_model_path, offline)
            if tok.pieces != self.tokenizer.pieces:
                raise ValueError("Assistant vocabulary differs from the student")
            self.assistant = assistant.to(device=self.device, dtype=self.dtype).eval()
        self.model.config.use_cache = not self.scratch

    @torch.inference_mode()
    def __call__(self, waves, languages):
        from utils.canary_batch import decode_rows, language_code

        langs = [language_code(lang or self.args.language) for lang in languages]
        targets = ([language_code(self.args.target_language)] * len(langs)
                   if getattr(self.args, "task", "transcribe") == "translate" else langs)
        if self.native:
            batch = self.processor.apply_transcription_request(
                audio=list(waves), source_language=langs, target_language=targets, punctuation=getattr(self.args, "punctuation", True))
        else:
            batch = self.extractor(list(waves), sampling_rate=16000, padding=True, return_tensors="pt")
            if self.scratch:
                batch["input_features"] = batch["input_features"].transpose(1, 2)
            prompts = [self.tokenizer.prompt(lang, getattr(self.args, "punctuation", True), target)
                       for lang, target in zip(langs, targets, strict=True)]
            batch["decoder_input_ids"] = torch.tensor(prompts)
        batch = {key: x.to(device=self.device, dtype=self.dtype if x.is_floating_point() else x.dtype)
                 for key, x in batch.items()}
        prompt = batch["decoder_input_ids"]
        if self.assistant is not None:
            if len(waves) != 1 or self.args.num_beams != 1:
                raise ValueError("Assisted decoding requires batch_size=1 and num_beams=1")
            batch["assistant_model"] = self.assistant
        ids = self.model.generate(**batch, num_beams=getattr(self.args, "num_beams", 1),
                                  max_new_tokens=self.args.max_new_tokens, synced_gpus=False)
        completions = ids[:, prompt.size(1):]
        if self.native:
            return self.processor.tokenizer.batch_decode(completions, skip_special_tokens=True)
        return decode_rows(self.tokenizer, completions, prompt)


def get_model_class(config=None):
    from canary import FlashCanary
    if config is not None and config.encoder_config.hidden_size == config.decoder_config.hidden_size:
        return CanaryForConditionalGeneration
    return FlashCanary


def load_processor(path=STUDENT, local_files_only=False):
    if path == TEACHER:
        return CanaryProcessor.from_pretrained(path, local_files_only=local_files_only)
    from utils.canary_batch import CanaryCollator
    tokenizer = load_tokenizer(path, local_files_only)
    return CanaryCollator(tokenizer)
