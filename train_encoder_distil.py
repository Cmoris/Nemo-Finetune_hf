"""Canary encoder KL with decoder CE and padding-aware frame selection."""
import torch
import torch.nn.functional as F
from train_distil import DistillationTrainer, main as train_main, parse_args
from utils.canary_batch import audio_inputs, student_inputs


def encoder_distillation_loss(student_hidden, teacher_hidden, temperature=1.5):
    """Frame-mean KL(teacher || student) over the hidden dimension after pooling."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student_hidden, teacher_hidden = student_hidden.float(), teacher_hidden.float()
    if student_hidden.shape[-1] != teacher_hidden.shape[-1]:
        raise ValueError("Projected student encoder width must match the teacher")
    frames = min(student_hidden.shape[1], teacher_hidden.shape[1])

    def pool(hidden):
        if hidden.shape[1] == frames:
            return hidden
        return F.adaptive_avg_pool1d(hidden.transpose(1, 2), frames).transpose(1, 2)

    width = teacher_hidden.shape[-1]
    student = F.log_softmax(pool(student_hidden).reshape(-1, width) / temperature, dim=-1)
    teacher = F.softmax(pool(teacher_hidden).reshape(-1, width) / temperature, dim=-1)
    return F.kl_div(student, teacher, reduction="batchmean") * temperature ** 2


class EncoderDistillationTrainer(DistillationTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**student_inputs(inputs), use_cache=False)
        with torch.no_grad(), self.accelerator.autocast():
            target = self.teacher.model.encoder(**audio_inputs(inputs))
        # Flash projects the encoder to the decoder width before cross-attention.
        hidden = outputs.encoder_last_hidden_state
        losses = []
        for row, frames in enumerate(target.attention_mask.sum(1).tolist()):
            losses.append(encoder_distillation_loss(hidden[row:row+1, :frames],
                          target.last_hidden_state[row:row+1, :frames], self.temperature))
        loss = self.loss_lambda * outputs.loss + (1 - self.loss_lambda) * torch.stack(losses).mean()
        return (loss, outputs) if return_outputs else loss


def main(argv=None):
    train_main(argv, trainer_class=EncoderDistillationTrainer)


if __name__ == "__main__":
    main()
