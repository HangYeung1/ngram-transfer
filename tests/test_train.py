"""End-to-end training on a tiny random Qwen3 and config validation."""

import contextlib
import errno
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from transformers import PreTrainedTokenizerBase, Qwen3Config, Qwen3ForCausalLM

import scripts.upload as upload_script
from ngram_transfer.checkpoint import PENDING_UPLOAD
from ngram_transfer.config import load_config
from ngram_transfer.data import write_jsonl
from ngram_transfer.device import fork_device_rng, pick_device, release_cuda_cache, release_mps_cache, synchronize
from ngram_transfer.evaluate import autocast
from ngram_transfer.memory import EngramConfig
from ngram_transfer.model import ModelConfig, QAModel
from ngram_transfer.observability import RunTrace, run_lock
from ngram_transfer.train import TrainConfig, train

PAD, EOS = 0, 1


class ByteTokenizer:
    """One token per UTF-8 byte, offset past the pad and EOS ids."""

    pad_token_id = PAD
    eos_token_id = EOS

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        """Encode text as byte tokens.

        Args:
            text: Text to encode.
            add_special_tokens: Ignored. This tokenizer never adds special tokens.

        Returns:
            ``input_ids`` for the UTF-8 bytes, offset past the pad and EOS ids.
        """
        return {"input_ids": [b + 2 for b in text.encode()]}

    def batch_decode(self, sequences: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        """Decode byte tokens, dropping pad and EOS.

        Args:
            sequences: Token-id sequences.
            skip_special_tokens: Ignored. Pad and EOS are always dropped.

        Returns:
            One string per sequence.
        """
        return [bytes(i - 2 for i in seq if i >= 2).decode(errors="replace") for seq in sequences]


class NoPadTokenizer(ByteTokenizer):
    """Byte tokenizer that reports no pad id."""

    pad_token_id = None


def tiny_qa(arch: str, strategy: str, tokenizer: ByteTokenizer | None = None) -> QAModel:
    """Build a seeded two-layer Qwen3 QA model for one condition.

    Args:
        arch: ``original``, ``engram``, or ``ffn``.
        strategy: ``full`` or ``lora``.
        tokenizer: Tokenizer to attach. The default is ``ByteTokenizer``.

    Returns:
        The constructed model.
    """
    shape: dict[str, Any] = {"vocab_size": 260, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2}
    heads: dict[str, Any] = {"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16}
    tokens: dict[str, Any] = {"pad_token_id": PAD, "eos_token_id": EOS, "bos_token_id": None}
    extra: dict[str, Any] = {"max_position_embeddings": 256, "tie_word_embeddings": True}

    torch.manual_seed(0)
    lm = Qwen3ForCausalLM(Qwen3Config(**shape, **heads, **tokens, **extra))

    engram = EngramConfig(
        layer_ids=[1], n_embed_per_ngram=16, n_head_per_ngram=2, table_size_per_head=[31, 37], compress_tokenizer=False
    )
    cfg = ModelConfig(arch=arch, strategy=strategy, engram=engram, lora_rank=2, lora_alpha=2)
    # The test double implements only the tokenizer methods training uses.
    return QAModel(cfg, lm, cast(PreTrainedTokenizerBase, tokenizer or ByteTokenizer()))


def write_splits(root: Path) -> None:
    """Write tiny train, dev, and HellaSwag splits.

    Args:
        root: Directory that receives the JSONL files.
    """
    qa = [{"id": f"q{i}", "question": f"q{i}?", "answer": "a", "aliases": ["a"]} for i in range(16)]
    hs = [{"id": f"h{i}", "query": "x", "choices": ["y", "z"], "label": i % 2} for i in range(3)]
    write_jsonl(root / "train.jsonl", qa)
    write_jsonl(root / "dev.jsonl", qa[:4])
    write_jsonl(root / "hs.jsonl", hs)


def tiny_train_config(root: Path, **overrides: Any) -> TrainConfig:
    """Write the tiny splits and return four 8-example steps over them.

    Args:
        root: Directory for the split files.
        **overrides: ``TrainConfig`` fields that replace the tiny defaults.

    Returns:
        The training settings.
    """
    write_splits(root)
    paths: dict[str, Any] = {"train_path": str(root / "train.jsonl"), "dev_path": str(root / "dev.jsonl")}
    sizes: dict[str, Any] = {"effective_batch_size": 8, "micro_batch_size": 4, "exposure": 32, "eval_batch_size": 4}
    return TrainConfig(**paths, **sizes, max_new_tokens=2, lr=1e-3, **overrides)


@pytest.mark.parametrize("arch,strategy", [("engram", "lora"), ("ffn", "full")])
def test_train_selects_and_saves_best_with_trajectory(tmp_path: Path, arch: str, strategy: str) -> None:
    """The saved checkpoint is the best dev result, and the live trajectory is scored.

    Args:
        tmp_path: Directory for the run and the splits.
        arch: ``engram`` or ``ffn``.
        strategy: ``lora`` or ``full``.
    """
    out = tmp_path / "run"
    tcfg = tiny_train_config(tmp_path, output_dir=str(out), trajectory_path=str(tmp_path / "hs.jsonl"), eval_every=16)

    qa = tiny_qa(arch, strategy)
    with RunTrace(out, "train") as trace:
        result = train(qa, tcfg, trace)

    assert result["total_steps"] == 4
    assert result["best"]["exposure"] in {16, 32}
    state = torch.load(result["best"]["checkpoint"])
    assert set(state) == set(qa.trainable_state_dict())
    assert json.loads((out / "result.json").read_text()) == result

    for exposure in (16, 32):
        metrics = json.loads((out / "eval" / f"exposure_{exposure}" / "metrics.json").read_text())
        assert metrics["hellaswag"]["n"] == 3
        assert (trace.path / "dev" / f"exposure_{exposure}.jsonl").is_file()

    events = [json.loads(line)["event"] for line in (trace.path / "events.jsonl").read_text().splitlines()]
    assert events.count("optimizer_step") == 4
    assert events.count("dev_evaluation") == 2
    assert events[-1] == "completed"


def test_sweep_checkpoint_survives_failed_upload_until_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed upload keeps the checkpoint until a later attempt succeeds.

    Args:
        tmp_path: Directory for the run.
        monkeypatch: Sets the bucket and replaces the upload call.
    """
    out = tmp_path / "sweep"
    tcfg = tiny_train_config(tmp_path, output_dir=str(out), eval_every=32, save="none")
    qa = tiny_qa("original", "lora")
    monkeypatch.setenv("HF_CHECKPOINT_BUCKET", "example/weights")
    api_calls = []

    def upload_files(self: Any, **kwargs: Any) -> None:
        """Record an upload and fail the first attempt.

        Args:
            self: Unused stand-in for the Hugging Face client.
            **kwargs: Arguments the upload call received.

        Raises:
            ConnectionError: On the first call.
        """
        api_calls.append(kwargs)
        if len(api_calls) == 1:
            raise ConnectionError("network error")

    monkeypatch.setattr(upload_script.HfApi, "batch_bucket_files", upload_files)

    with RunTrace(out, "train") as trace:
        training_result = train(qa, tcfg, trace, upload_best=True)

    checkpoint = out / "checkpoints" / "exposure_32.pt"
    assert set(torch.load(checkpoint)) == set(qa.trainable_state_dict())
    assert (out / PENDING_UPLOAD).is_file()
    assert not api_calls
    assert json.loads((out / "result.json").read_text()) == training_result

    with run_lock(out):
        assert upload_script.upload_pending(tmp_path) == 1
    assert not api_calls
    assert upload_script.upload_pending(tmp_path) == 1
    assert checkpoint.is_file()

    monkeypatch.delenv("HF_CHECKPOINT_BUCKET")
    assert upload_script.upload_pending(tmp_path) == 0

    first, second = api_calls
    assert first == second
    assert second["bucket_id"] == "example/weights"
    assert [path for path, _ in second["add"]] == [out / "config.json", checkpoint]
    config_key, checkpoint_key = [key for _, key in second["add"]]
    assert Path(config_key).name == "config.json"
    assert Path(checkpoint_key).name == "exposure_32.pt"

    result = json.loads((out / "result.json").read_text())
    assert result["hub_checkpoint"]["uri"] == f"hf://buckets/example/weights/{checkpoint_key}"
    assert not (out / PENDING_UPLOAD).exists()
    assert not checkpoint.exists()


def test_sweep_stops_before_training_when_checkpoint_will_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Training does not start when the checkpoint will not fit on disk.

    Args:
        tmp_path: Directory for the run.
        monkeypatch: Sets the bucket and reports a full disk.
    """
    out = tmp_path / "sweep"
    tcfg = tiny_train_config(tmp_path, output_dir=str(out), eval_every=32, save="none")
    qa = tiny_qa("original", "lora")
    monkeypatch.setenv("HF_CHECKPOINT_BUCKET", "example/weights")
    monkeypatch.setattr("ngram_transfer.checkpoint.shutil.disk_usage", lambda path: SimpleNamespace(free=0))

    with pytest.raises(OSError) as error, RunTrace(out, "train") as trace:
        train(qa, tcfg, trace, upload_best=True)

    assert error.value.errno == errno.ENOSPC
    assert not (out / "metrics.jsonl").exists()
    assert not (out / PENDING_UPLOAD).exists()


def test_cpu_device_helpers_leave_accelerators_and_restore_rng() -> None:
    """An explicit CPU device is used, and a fork restores the CPU generator."""
    assert pick_device("cpu").type == "cpu"
    device = torch.device("cpu")
    synchronize(device)
    release_mps_cache(device)
    release_cuda_cache(device)

    torch.manual_seed(0)
    expected = torch.rand(1)
    torch.manual_seed(0)
    with fork_device_rng(device):
        torch.rand(4)
    assert torch.equal(torch.rand(1), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_scoring_fork_restores_the_device_generator() -> None:
    """A fork restores the CUDA generator."""
    device = pick_device(None)
    assert device.type == "cuda"
    torch.cuda.manual_seed(0)
    expected = torch.rand(1, device=device)
    torch.cuda.manual_seed(0)
    with fork_device_rng(device):
        torch.rand(4, device=device)
    assert torch.equal(torch.rand(1, device=device), expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
@pytest.mark.parametrize("mixed_precision", [False, True], ids=["fp32", "bf16"])
def test_engram_table_updates_match_cpu_on_mps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed_precision: bool
) -> None:
    """Engram table updates on MPS match the CPU updates.

    Args:
        tmp_path: Directory for the two runs.
        monkeypatch: Disables autocast for the float32 case.
        mixed_precision: Whether the MPS run uses bfloat16 autocast.
    """
    if not mixed_precision:
        monkeypatch.setattr("ngram_transfer.train.autocast", lambda device: contextlib.nullcontext())

    tcfg = tiny_train_config(tmp_path, eval_every=32, save="none")

    cpu_qa = tiny_qa("engram", "lora")
    mps_qa = tiny_qa("engram", "lora")
    mps_qa.model.load_state_dict(cpu_qa.model.state_dict())
    device = pick_device(None)
    assert device.type == "mps"
    mps_qa.model.to(device)

    if mixed_precision:
        with autocast(device):
            assert torch.is_autocast_enabled("mps")
            assert torch.get_autocast_dtype("mps") == torch.bfloat16

    cpu_tables = cpu_qa.param_groups()["tables"]
    initial_tables = [table.detach().clone() for table in cpu_tables]
    assert initial_tables

    for device, qa in (("cpu", cpu_qa), ("mps", mps_qa)):
        out = tmp_path / device
        with RunTrace(out, "train") as trace:
            result = train(qa, replace(tcfg, output_dir=str(out)), trace)
        assert result["total_steps"] == 4

    for initial, cpu_table, mps_table in zip(initial_tables, cpu_tables, mps_qa.param_groups()["tables"], strict=True):
        cpu_update = cpu_table.detach() - initial
        mps_update = mps_table.detach().cpu() - initial
        updated_rows = cpu_update.ne(0).any(dim=1)
        assert updated_rows.any()
        assert torch.equal(mps_update.ne(0).any(dim=1), updated_rows)

        if mixed_precision:
            # Small bf16 gradient differences can change individual Adam updates near zero.
            relative_error = (mps_update - cpu_update).norm() / cpu_update.norm()
            assert float(relative_error) < 0.1
        else:
            torch.testing.assert_close(mps_update, cpu_update, atol=1e-6, rtol=1e-3)


@pytest.mark.parametrize(
    "override,message",
    [
        ("train.exposure=100", "multiple of train.effective_batch_size"),
        ("train.micro_batch_size=5", "multiple of train.micro_batch_size"),
        ("train.save=all", "train.save"),
        ("train.exposre=320", "unknown train settings"),
        ("model.arch=moe", "model.arch"),
    ],
)
def test_invalid_config_is_rejected(override: str, message: str) -> None:
    """A bad override is rejected with its specific message.

    Args:
        override: ``section.key=value`` text to apply.
        message: Text expected in the ``ValueError``.
    """
    with pytest.raises(ValueError, match=message):
        load_config({"model": {}, "train": {}}, overrides=[override])


@pytest.mark.parametrize("override", ["log_every=0", "eval_batch_size=0", "max_length=0", "max_new_tokens=-1"])
def test_non_positive_train_sizes_are_rejected(override: str) -> None:
    """A non-positive training size is rejected.

    Args:
        override: ``name=value`` text for one training size.
    """
    name = override.split("=")[0]
    with pytest.raises(ValueError, match=f"train.{name} must be positive"):
        load_config({"model": {}, "train": {}}, overrides=[f"train.{override}"])


def test_pad_token_id_falls_back_from_tokenizer_to_lm_config() -> None:
    """The pad id comes from the tokenizer, then the model config, then its EOS id."""
    qa = tiny_qa("original", "full", NoPadTokenizer())
    assert qa.pad_token_id == PAD

    qa.lm.config.pad_token_id = None
    qa.lm.config.eos_token_id = [EOS, 7]
    assert qa.pad_token_id == EOS

    qa.lm.config.eos_token_id = []
    with pytest.raises(ValueError, match="no pad or EOS token ID"):
        _ = qa.pad_token_id
