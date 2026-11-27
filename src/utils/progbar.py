import lightning as L


class StreamingProgress(L.pytorch.callbacks.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if not trainer.is_global_zero:
            return
        if batch_idx % trainer.log_every_n_steps != 0:
            return
        metrics = {k: v.item() for k, v in trainer.callback_metrics.items()}
        metrics = {k: v for k, v in metrics.items() if "lr" not in k}
        metrics_str = "   ".join("{}: {:.4e}".format(k, v) for k, v in metrics.items())
        print(
            f"E{trainer.current_epoch}/B{batch_idx}[{trainer.num_training_batches}]",
            f"metrics={metrics_str}",
            flush=True,
        )
