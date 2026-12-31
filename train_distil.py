"""Canary training with a frozen teacher and separate decoder vocabularies."""
import torch
import torch.nn.functional as F
from transformers import Trainer

from utils.canary_batch import student_inputs


def distillation_loss(student_logits, teacher_logits, labels, temperature=1.5):
    """KL for equal vocabularies or teacher distributions already mapped to Flash."""
    if temperature <= 0 or student_logits.shape != teacher_logits.shape:
        raise ValueError("Expected matched logit shapes and positive temperature")
    mask = labels.ne(-100)
    if not mask.any():
        return student_logits.sum() * 0
    s = (student_logits[mask].float() / temperature).log_softmax(-1)
    t = (teacher_logits[mask].detach().float() / temperature).softmax(-1)
    return F.kl_div(s, t, reduction="batchmean") * temperature ** 2


def parse_args(argv=None, parser=None):
    from train import parse_args as parse
    return parse(argv, distil=True, parser=parser)


def build_student(args, teacher_config=None, processor=None):
    from utils.model_loader import load_student
    return load_student(args)[0]


def main(argv=None, **kwargs):
    from train import main as run
    return run(argv, distil=True, **kwargs)



class TextBridge:
    """Group next-token probabilities by first visible character, space, EOS or control."""
    def __init__(self, student, teacher, teacher_dim, device):
        symbols = {}

        def groups(pieces, eos):
            indices = []
            for i, piece in enumerate(pieces):
                if i == eos:
                    key = "EOS"
                elif not piece or piece.startswith("<"):
                    key = "control"
                else:
                    key = piece.lstrip("▁Ġ")[:1] or " "
                indices.append(symbols.setdefault(key, len(symbols)))
            return torch.tensor(indices, device=device)

        self.student = groups(student.pieces, student.eos_id)
        pieces = [""] * teacher_dim
        for piece, idx in teacher.get_vocab().items():
            if idx < teacher_dim:
                pieces[idx] = piece
        # Teacher-only characters have no Flash token to carry their mass.
        # Fold them into the existing catch-all bin so lifted targets stay normalized.
        student_groups = len(symbols)
        fallback = symbols.get("control", int(self.student[student.eos_id]))
        self.teacher = groups(pieces, teacher.convert_tokens_to_ids("<|endoftext|>"))
        self.teacher[self.teacher >= student_groups] = fallback
        self.size = student_groups

    def project(self, logits, groups, temperature):
        probs = (logits.float() / temperature).softmax(dim=-1)
        return probs.new_zeros(len(probs), self.size).scatter_add(1, groups.expand_as(probs), probs)

    def lift(self, student, teacher, positions, temperature):
        """Preserve the conditional Flash distribution inside each character group.

        The KL on this lifted target equals the group KL, while policy features
        such as top-k have the student's vocabulary dimension.
        """
        rows, s, t = positions.unbind(1)
        raw = student.detach().float() / temperature
        token = raw[rows, s].softmax(-1)
        source = self.project(student.detach()[rows, s], self.student, temperature)
        target = self.project(teacher[rows, t], self.teacher, temperature)
        ratio = (target / source.clamp_min(1e-30))[:, self.student]
        raw[rows, s] = (token * ratio).clamp_min(1e-30).log()
        return raw * temperature

    def loss(self, student, teacher, positions, temperature):
        rows, s, t = positions.unbind(dim=1)
        ps = self.project(student[rows, s], self.student, temperature)
        pt = self.project(teacher[rows, t], self.teacher, temperature)
        return F.kl_div(ps.clamp_min(1e-30).log(), pt, reduction="batchmean") * temperature ** 2


class DistillationTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, loss_lambda=0.5, temperature=1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.loss_lambda = loss_lambda
        self.temperature = temperature
        self.teacher = teacher_model
        self.teacher_model = teacher_model
        self.adapters = hasattr(self.model, "peft_config")
        student = self.model.get_base_model() if self.adapters else self.model
        self.encoder = student.get_encoder() if hasattr(student, "get_encoder") else student.encoder
        self.encoder_frozen = not any(p.requires_grad for p in self.encoder.parameters())
        if self.teacher is not None:
            if self.args.n_gpu > 1:
                raise ValueError("多卡蒸馏请通过 torchrun 启动，每个进程加载一份教师模型")
            self.teacher.requires_grad_(False).eval().to(self.args.device)
            self.bridge = TextBridge(self.data_collator.tokenizer, self.data_collator.teacher_processor.tokenizer,
                                     self.teacher.config.vocab_size, self.args.device)

    def aligned_outputs(self, model, inputs, hidden=False):
        outputs = model(**student_inputs(inputs), use_cache=False, output_hidden_states=hidden)
        with torch.no_grad(), self.accelerator.autocast():
            teacher = self.teacher(**inputs["teacher"], use_cache=False, output_hidden_states=hidden)
            target = self.bridge.lift(outputs.logits, teacher.logits, inputs["positions"], self.temperature)
        return outputs, teacher, target

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Adapter checkpoints omit batch-norm buffers. Keep frozen running statistics reproducible.
        if self.encoder_frozen:
            self.encoder.eval()
        elif self.adapters:
            for layer in self.encoder.modules():
                if isinstance(layer, torch.nn.BatchNorm1d):
                    layer.eval()
        batch = student_inputs(inputs)
        teacher_inputs = inputs.get("teacher")
        positions = inputs.get("positions")
        if self.teacher is not None:
            with torch.no_grad():
                teacher_logits = self.teacher(**teacher_inputs, use_cache=False).logits
        outputs = model(**batch, use_cache=False)
        loss = outputs.loss
        if self.teacher is not None:
            kl = self.bridge.loss(outputs.logits, teacher_logits, positions, self.temperature)
            loss = self.loss_lambda * loss + (1 - self.loss_lambda) * kl
        return (loss, outputs) if return_outputs else loss


if __name__ == "__main__":
    main(trainer_class=DistillationTrainer)
