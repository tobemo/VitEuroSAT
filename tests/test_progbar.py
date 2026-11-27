from types import SimpleNamespace

from src.utils.progbar import StreamingProgress


class Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


def make_trainer(*, batch_idx: int, is_global_zero: bool = True):
    return SimpleNamespace(
        batch_idx=batch_idx,
        callback_metrics={
            "train/loss": Scalar(0.125),
            "train/acc_step": Scalar(0.5),
            "train/lr": Scalar(0.001),
        },
        current_epoch=2,
        is_global_zero=is_global_zero,
        log_every_n_steps=5,
        num_training_batches=100,
    )


def test_streaming_progress_prints_metrics_at_log_interval(capsys) -> None:
    trainer = make_trainer(batch_idx=10)

    StreamingProgress().on_train_batch_end(trainer, None, None, None, 10)

    output = capsys.readouterr().out
    assert "E2/B10[100]" in output
    assert "train/loss: 1.2500e-01" in output
    assert "train/acc_step: 5.0000e-01" in output
    assert "train/lr" not in output


def test_streaming_progress_skips_non_zero_rank(capsys) -> None:
    trainer = make_trainer(batch_idx=10, is_global_zero=False)

    StreamingProgress().on_train_batch_end(trainer, None, None, None, 10)

    assert capsys.readouterr().out == ""


def test_streaming_progress_skips_non_log_batch(capsys) -> None:
    trainer = make_trainer(batch_idx=9)

    StreamingProgress().on_train_batch_end(trainer, None, None, None, 9)

    assert capsys.readouterr().out == ""
