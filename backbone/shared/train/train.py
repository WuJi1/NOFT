"""Train one task and finalize NOFT statistics before saving the checkpoint."""

from core import (
    load_config,
    load_model_for_train,
    save_model,
    make_supervised_data_module,
)
from method.base.callback import CLTrainerCallback


def _finalize_deferred_cl_training(model, trainer, model_args) -> None:
    """Dispatch method finalization after every rank has left Trainer.train()."""
    core_model = getattr(trainer, "model", None) or model
    while hasattr(core_model, "module"):
        core_model = core_model.module
    integration = getattr(core_model, "_integration", None)
    if integration is None or not bool(
        getattr(integration, "defer_train_end_finalization", False)
    ):
        return

    finalize = getattr(integration, "finalize_after_trainer_train", None)
    if not callable(finalize):
        raise RuntimeError(
            f"{type(integration).__name__} defers train-end finalization but exposes no finalizer."
        )

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    finalize(
        core_model,
        core_model.cl_context,
        int(getattr(model_args, "cur_task", 0) or 0),
        trainer=trainer,
    )


def train():
    from backbone.shared.runtime_logging import configure_prism_logging_from_env

    configure_prism_logging_from_env("TRAIN")

    from backbone.shared.train.checkpoint_use_reentrant_patch import (
        apply_gradient_checkpoint_use_reentrant_false,
    )

    apply_gradient_checkpoint_use_reentrant_false()

    try:
        import deepspeed.runtime.utils as _ds_util

        _ds_util.see_memory_usage = lambda msg, force=False: None
    except Exception:
        pass

    model_args, data_args, training_args = load_config()
    # Seed the model and the calibration data sampler before creating Trainer.
    from transformers import set_seed
    set_seed(training_args.seed)
    model, tokenizer, data_args = load_model_for_train(model_args, data_args, training_args)

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    cl_cb = CLTrainerCallback(model_args, model)
    if str(getattr(model_args, "backbone", "")).strip().lower() == "qwen3vl":
        from backbone.qwen3vl.trainer import Qwen3VLTrainer as TrainerClass

        trainer_interface = {"processing_class": tokenizer}
    else:
        from backbone.shared.train.trainer import MLLMTrainer as TrainerClass

        # Transformers 4.31 LLaVA path: preserve the original constructor.
        trainer_interface = {"tokenizer": tokenizer}

    trainer = TrainerClass(
        model=model,
        args=training_args,
        callbacks=[cl_cb],
        **trainer_interface,
        **data_module,
    )
    cl_cb.trainer = trainer

    # The previous task was loaded explicitly. Start a new optimizer for this task.
    trainer.train()
    _finalize_deferred_cl_training(model, trainer, model_args)

    if training_args.local_rank in (-1, 0):
        print('Training completed, saving model...')
    save_model(model, training_args, trainer=trainer)


if __name__ == "__main__":
    train()
