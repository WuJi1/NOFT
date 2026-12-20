from pathlib import Path

import run


def test_oom_detection_accepts_cuda_and_deepspeed_sigkill_reports():
    assert run._failure_looks_like_oom(1, "torch.OutOfMemoryError: CUDA out of memory")
    assert run._failure_looks_like_oom(
        247, "worker exits with return code = -9"
    )
    assert not run._failure_looks_like_oom(
        1,
        "Killing sibling with return code = -9\n"
        "failing worker exits with return code = 1",
    )
    assert run._failure_looks_like_oom(137, "")
    assert run._failure_looks_like_oom(
        250,
        "magma_queue::setup_ptrArray(): Assertion `ptrArray__ != NULL' failed.",
    )
    assert not run._failure_looks_like_oom(250, "unrelated assertion failed")
    assert not run._failure_looks_like_oom(1, "ValueError: bad dataset")


def test_oom_batch_fallback_preserves_global_batch():
    assert run._next_oom_batch_size(
        12, target_global_batch=48, num_gpus=4
    ) == (6, 2)
    assert run._next_oom_batch_size(
        6, target_global_batch=48, num_gpus=4
    ) == (3, 4)
    assert run._next_oom_batch_size(
        3, target_global_batch=48, num_gpus=4
    ) == (1, 12)
    assert run._next_oom_batch_size(
        1, target_global_batch=48, num_gpus=4
    ) is None


def test_read_log_since_is_attempt_local(tmp_path: Path):
    log = tmp_path / "train.log"
    log.write_text("old OOM\n", encoding="utf-8")
    offset = log.stat().st_size
    with log.open("a", encoding="utf-8") as stream:
        stream.write("new ValueError\n")

    assert run._read_log_since(log, offset) == "new ValueError\n"
