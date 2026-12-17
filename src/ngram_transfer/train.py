"""Training loop shared by all conditions."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import torch
import torch.nn.functional as F

from .checkpoint import checkpoint_bucket, ensure_checkpoint_space, publish_training_result
from .data import QAExample, collate_train, encode_train_example, read_jsonl, split_path, to_examples
from .device import fork_device_rng, peak_memory_bytes, release_mps_cache, reset_peak_memory, synchronize
from .evaluate import autocast, generate_answers, hellaswag, qa_device, summarize, summarize_hellaswag
from .observability import RunTrace, artifact, atomic_path, gpu_memory, publish_file

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .model import QAModel


@dataclass
class TrainConfig:
    """Training settings shared by every condition.

    Attributes:
        train_path: Training split (JSONL).
        dev_path: Dev split used for checkpoint selection (JSONL).
        output_dir: Run directory.
        seed: Seed for example order and module initialization.
        lr: Backbone (full) or LoRA learning rate. It is tuned per cell.
        addition_lr: Engram or FFN dense-parameter learning rate. It is fixed across cells.
        table_lr: Engram table learning rate (SparseAdam). It is fixed across cells.
        weight_decay: AdamW weight decay.
        effective_batch_size: Examples per optimizer step.
        micro_batch_size: Examples per forward pass. Changes memory, not the update.
        max_length: Truncation length of a training sequence in tokens.
        exposure: Total training examples seen.
        eval_every: Examples between dev evaluations.
        warmup_ratio: Fraction of steps with linear warmup before linear decay.
        grad_clip: Global norm clip for dense parameters.
        eval_batch_size: Batch size for dev generation and trajectory scoring.
        max_new_tokens: Generation budget for dev answers.
        dev_limit: Evaluate only the first N dev items, or all if None.
        trajectory_path: HellaSwag rows to score on the live weights at every
            dev evaluation, or None to skip.
        save: ``best`` writes the selected checkpoint after training; ``none`` writes no weights.
        log_every: Optimizer steps between ``metrics.jsonl`` step records.

    Raises:
        ValueError: If ``save`` is unknown, a size is not positive, or the
            batch, exposure, and evaluation interval are not multiples as required.
    """

    train_path: str = str(split_path("triviaqa_train"))
    dev_path: str = str(split_path("triviaqa_dev"))
    output_dir: str = "runs/debug"
    seed: int = 0

    lr: float = 1e-5
    addition_lr: float = 4e-4
    table_lr: float = 2e-3
    weight_decay: float = 0.0
    effective_batch_size: int = 32
    micro_batch_size: int = 16
    max_length: int = 128

    exposure: int = 30_720
    eval_every: int = 5_120
    warmup_ratio: float = 0.03
    grad_clip: float = 1.0

    eval_batch_size: int = 64
    max_new_tokens: int = 16
    dev_limit: int | None = None
    trajectory_path: str | None = None
    save: str = "best"
    log_every: int = 10

    def __post_init__(self) -> None:
        """Reject settings that cannot form a complete training run.

        Raises:
            ValueError: If ``save`` is unknown, a size is not positive, or the
                batch, exposure, and evaluation interval are not multiples as required.
        """
        if self.save not in {"best", "none"}:
            raise ValueError(f"train.save must be best or none, got {self.save!r}")

        batch_sizes = ("effective_batch_size", "micro_batch_size", "eval_batch_size")
        lengths = ("max_length", "max_new_tokens")
        intervals = ("exposure", "eval_every", "log_every")
        for name in batch_sizes + lengths + intervals:
            if getattr(self, name) <= 0:
                raise ValueError(f"train.{name} must be positive")

        if self.effective_batch_size % self.micro_batch_size:
            raise ValueError("train.effective_batch_size must be a multiple of train.micro_batch_size")
        for name in ("exposure", "eval_every"):
            if getattr(self, name) % self.effective_batch_size:
                raise ValueError(f"train.{name} must be a multiple of train.effective_batch_size")


def make_optimizers(
    qa: QAModel, lr: float, addition_lr: float, table_lr: float, weight_decay: float
) -> list[torch.optim.Optimizer]:
    """Create the optimizers for a condition's parameter groups.

    Dense parameters share one AdamW with a named group each. Engram tables use
    SparseAdam, so rows absent from a batch are not updated.

    Args:
        qa: The ``QAModel`` to train.
        lr: Backbone or LoRA learning rate.
        addition_lr: Dense added-parameter learning rate.
        table_lr: Engram table learning rate.
        weight_decay: AdamW weight decay.

    Returns:
        ``[AdamW]``, plus ``SparseAdam`` when the condition has tables.
    """
    groups = qa.param_groups()
    dense = []
    if groups["backbone"]:
        dense.append({"params": groups["backbone"], "lr": lr, "name": "backbone"})
    if groups["addition_dense"]:
        dense.append({"params": groups["addition_dense"], "lr": addition_lr, "name": "addition_dense"})

    opts: list[torch.optim.Optimizer] = [torch.optim.AdamW(dense, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))]
    if groups["tables"]:
        opts.append(torch.optim.SparseAdam(groups["tables"], lr=table_lr))
    return opts


def example_order(n: int, exposure: int, seed: int) -> list[int]:
    """Return the training example order: concatenated per-epoch permutations.

    The order depends only on its arguments, so every condition sees the same
    examples in the same order for a given seed.

    Args:
        n: Number of training examples.
        exposure: Number of indices to return.
        seed: Generator seed.

    Returns:
        ``exposure`` example indices.
    """
    g = torch.Generator().manual_seed(seed)
    order: list[int] = []
    while len(order) < exposure:
        order.extend(torch.randperm(n, generator=g).tolist())
    return order[:exposure]


def lr_lambda(total_steps: int, warmup_ratio: float) -> Callable[[int], float]:
    """Build a linear warmup then linear decay multiplier for ``LambdaLR``.

    Args:
        total_steps: Number of optimizer steps.
        warmup_ratio: Fraction of steps spent warming up (at least one step).

    Returns:
        A function from step index to learning-rate multiplier, 0 at ``total_steps``.
    """
    warmup = max(1, int(round(total_steps * warmup_ratio)))

    def f(step: int) -> float:
        """Return the learning-rate multiplier at one step.

        Args:
            step: Optimizer step index, from 0.

        Returns:
            The multiplier, rising to 1 during warmup, then falling to 0.
        """
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return f


def answer_token_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Sum next-token cross-entropy over labeled (answer and EOS) positions.

    Args:
        logits: Model outputs, [B, T, vocab].
        labels: Target IDs with -100 at ignored positions, [B, T].

    Returns:
        The summed loss and the number of labeled target tokens.
    """
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]

    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss, int((shift_labels != -100).sum())


def _is_better(cur: dict, best: dict | None) -> bool:
    """Compare dev results by EM, then F1, then earlier exposure.

    Args:
        cur: New dev summary with ``em``, ``f1``, and ``exposure``.
        best: Best summary so far, or None.

    Returns:
        Whether ``cur`` should replace ``best``.
    """
    if best is None:
        return True
    return (cur["em"], cur["f1"], -cur["exposure"]) > (best["em"], best["f1"], -best["exposure"])


def _optimizer_step(
    qa: QAModel,
    batch: list[dict],
    tcfg: TrainConfig,
    opts: Sequence[torch.optim.Optimizer],
    scheds: Sequence[torch.optim.lr_scheduler.LRScheduler],
    clip_params: list[torch.Tensor],
    device: torch.device,
) -> dict:
    """Accumulate gradients over microbatches and apply one update.

    Each microbatch loss is divided by the answer tokens in the whole effective
    batch, so the update does not depend on the microbatch size.

    Args:
        qa: The ``QAModel`` being trained.
        batch: Encoded examples of one effective batch.
        tcfg: Training settings (microbatch size and clip norm).
        opts: Optimizers from ``make_optimizers``.
        scheds: One learning-rate scheduler per optimizer.
        clip_params: Dense parameters whose global gradient norm is clipped.
        device: Device of the model.

    Returns:
        The mean answer-token loss, gradient norm before clipping, answer token
        count, the first dense group's learning rate as ``lr``, and every
        group's learning rate as ``learning_rates_used``, all for this update.
    """
    n_tokens = sum(sum(1 for label in f["labels"][1:] if label != -100) for f in batch)
    loss_total = 0.0

    for m in range(0, len(batch), tcfg.micro_batch_size):
        mb = collate_train(batch[m : m + tcfg.micro_batch_size], qa.pad_token_id)
        mb = {k: v.to(device) for k, v in mb.items()}
        with autocast(device):
            logits = qa.model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"]).logits
        loss_sum, _ = answer_token_loss(logits, mb["labels"])
        (loss_sum / n_tokens).backward()
        loss_total += loss_sum.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(clip_params, tcfg.grad_clip) if clip_params else torch.tensor(0.0)
    lr = opts[0].param_groups[0]["lr"]
    lrs = {group.get("name", "tables"): group["lr"] for opt in opts for group in opt.param_groups}

    for o in opts:
        o.step()
    for s in scheds:
        s.step()
    for o in opts:
        o.zero_grad(set_to_none=True)

    return {
        "loss": loss_total / n_tokens,
        "grad_norm": float(grad_norm),
        "lr": lr,
        "learning_rates_used": lrs,
        "answer_tokens": n_tokens,
    }


def _prepare_output(qa: QAModel, out_dir: Path, save: str) -> None:
    """Create the run directory and check that its checkpoint will fit.

    Args:
        qa: Model whose trainable weights will be saved.
        out_dir: Run directory.
        save: Effective checkpoint policy.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if save == "best":
        checkpoint_dir = out_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        weights_bytes = sum(p.numel() * p.element_size() for p in qa.model.parameters() if p.requires_grad)
        ensure_checkpoint_space(checkpoint_dir, weights_bytes)


def _save_checkpoint(state: dict[str, torch.Tensor], path: Path, exposure: int, trace: RunTrace) -> None:
    """Write the selected weights atomically and record the file in the trace.

    Args:
        state: Output of ``QAModel.trainable_state_dict``.
        path: Checkpoint file.
        exposure: Training exposure of the weights.
        trace: Trace of this training attempt.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_checkpoint_space(path.parent, sum(tensor.numel() * tensor.element_size() for tensor in state.values()))
    with atomic_path(path) as staged:
        torch.save(state, staged)
    trace.event("checkpoint_saved", exposure=exposure, checkpoint=artifact(path))


def _load_splits(tcfg: TrainConfig) -> tuple[list[QAExample], list[QAExample], list[dict] | None]:
    """Read the training, dev, and optional HellaSwag trajectory splits.

    Args:
        tcfg: Training settings with the split paths and ``dev_limit``.

    Returns:
        Training examples, dev examples, and HellaSwag rows or None.
    """
    train_ex = to_examples(read_jsonl(tcfg.train_path))
    dev_ex = to_examples(read_jsonl(tcfg.dev_path))[: tcfg.dev_limit]
    trajectory_rows = read_jsonl(tcfg.trajectory_path) if tcfg.trajectory_path else None
    return train_ex, dev_ex, trajectory_rows


def _optimization(
    qa: QAModel,
    tcfg: TrainConfig,
    total_steps: int,
) -> tuple[list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LambdaLR], list[torch.Tensor]]:
    """Build the optimizers, their schedules, and the parameters to clip.

    Args:
        qa: The ``QAModel`` to train.
        tcfg: Training settings.
        total_steps: Number of optimizer steps.

    Returns:
        The optimizers, one warmup-then-decay schedule per optimizer, and the
        backbone and dense added parameters whose gradient norm is clipped.
    """
    opts = make_optimizers(qa, tcfg.lr, tcfg.addition_lr, tcfg.table_lr, tcfg.weight_decay)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(total_steps, tcfg.warmup_ratio)) for o in opts]
    groups = qa.param_groups()
    return opts, scheds, groups["backbone"] + groups["addition_dense"]


def _select(
    qa: QAModel, rec: dict, out_dir: Path, save: str, trace: RunTrace
) -> tuple[dict, dict[str, torch.Tensor] | None]:
    """Make a dev result the selected one and buffer its weights if they will be saved.

    Args:
        qa: The ``QAModel`` being trained.
        rec: Dev result that beats the current selection.
        out_dir: Run directory.
        save: Checkpoint policy. Only ``best`` buffers weights.
        trace: Trace of this training attempt.

    Returns:
        The selection with its checkpoint path, and the trainable weights in
        host memory, or None when they will not be saved.
    """
    best = {**rec, "checkpoint": str(out_dir / "checkpoints" / f"exposure_{rec['exposure']}.pt")}
    if save != "best":
        return best, None

    state = qa.trainable_state_dict()
    trace.event("best_weights_buffered", exposure=rec["exposure"], location="host_memory")
    return best, state


def _log(log_f: TextIO, rec: dict) -> None:
    """Append a record to ``metrics.jsonl`` and log it.

    Args:
        log_f: Open ``metrics.jsonl`` file.
        rec: JSON-serializable record.
    """
    log_f.write(json.dumps(rec) + "\n")
    log_f.flush()
    logger.info(json.dumps(rec))


def _synchronize(device: torch.device, step: int, log_every: int) -> None:
    """Wait for the step's device work, and drop the MPS cache on log steps.

    Args:
        device: Device of the model.
        step: Zero-based optimizer step just finished.
        log_every: Steps between MPS cache drops.
    """
    synchronize(device)
    if (step + 1) % log_every == 0:
        release_mps_cache(device)


def _score_exposure(
    qa: QAModel,
    dev_ex: list[QAExample],
    trajectory_rows: list[dict] | None,
    tcfg: TrainConfig,
    trace: RunTrace,
    log_f: TextIO,
    device: torch.device,
    out_dir: Path,
    save: str,
    exposure: int,
    step: int,
    best: dict | None,
    best_state: dict[str, torch.Tensor] | None,
) -> tuple[dict | None, dict[str, torch.Tensor] | None]:
    """Score dev, keep a better checkpoint in memory, and score the live trajectory.

    Args:
        qa: The ``QAModel`` being trained.
        dev_ex: Dev examples.
        trajectory_rows: HellaSwag rows, or None to skip the live trajectory.
        tcfg: Training settings.
        trace: Trace of this training attempt.
        log_f: Open ``metrics.jsonl`` file.
        device: Device of the model.
        out_dir: Run directory.
        save: Effective checkpoint policy.
        exposure: Training examples seen so far.
        step: Optimizer steps taken so far.
        best: Dev summary selected so far.
        best_state: Buffered weights of that summary, if they will be saved.

    Returns:
        The selected dev summary and its buffered weights.
    """
    rec = evaluate_dev(qa, dev_ex, tcfg, exposure, step, trace, best)
    _log(log_f, {"dev": rec})

    if _is_better(rec, best):
        # Drop the previous copy first so host RAM holds at most one extra state.
        best_state = None
        best, best_state = _select(qa, rec, out_dir, save, trace)

    if trajectory_rows is not None:
        trajectory = evaluate_trajectory(qa, trajectory_rows, tcfg.eval_batch_size, exposure, out_dir, trace)
        _log(log_f, {"trajectory": trajectory})

    release_mps_cache(device)
    qa.model.train()
    return best, best_state


def train(
    qa: QAModel, tcfg: TrainConfig, trace: RunTrace, extra_config: dict | None = None, *, upload_best: bool = False
) -> dict:
    """Train ``qa`` under ``tcfg`` and select the best dev checkpoint.

    Writes ``config.json``, ``metrics.jsonl``, and ``result.json`` to
    ``tcfg.output_dir``. With ``save == "best"`` the selected weights are held
    in host memory during training and written once, to
    ``checkpoints/exposure_<N>.pt``, after the last step. Per-step events and
    dev predictions go to ``trace``. If ``tcfg.trajectory_path`` is set,
    HellaSwag is also scored on the live weights at every dev evaluation.
    If a Hub destination is set, the result is published with a separate
    pending record for the upload worker.

    Args:
        qa: The ``QAModel`` to train, modified in place.
        tcfg: Training settings.
        trace: Trace of this training attempt.
        extra_config: Additional entries for ``config.json``, such as the model config.
        upload_best: Capture the best weights for Hub uploads even with ``save == "none"``.

    Returns:
        The contents of ``result.json``: the selected dev result, timing, peak
        GPU memory, parameter counts, and step count.
    """
    out_dir = Path(tcfg.output_dir)
    bucket_id = checkpoint_bucket()
    save = "best" if upload_best and bucket_id else tcfg.save
    _prepare_output(qa, out_dir, save)

    device = qa_device(qa)
    train_ex, dev_ex, trajectory_rows = _load_splits(tcfg)
    features = [encode_train_example(qa.tokenizer, e, tcfg.max_length) for e in train_ex]
    order = example_order(len(features), tcfg.exposure, tcfg.seed)
    total_steps = tcfg.exposure // tcfg.effective_batch_size
    trace.event("data_prepared", train_items=len(train_ex), dev_items=len(dev_ex), steps=total_steps)

    opts, scheds, clip_params = _optimization(qa, tcfg, total_steps)
    summary = qa.param_summary()
    config = {"train": asdict(tcfg), "params": summary, **(extra_config or {})}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    reset_peak_memory(device)
    best: dict | None = None
    best_state: dict[str, torch.Tensor] | None = None
    t_start = time.perf_counter()
    train_time = 0.0
    qa.model.train()

    with open(out_dir / "metrics.jsonl", "w") as log_f:
        for step in range(total_steps):
            t0 = time.perf_counter()
            idx = order[step * tcfg.effective_batch_size : (step + 1) * tcfg.effective_batch_size]
            stats = _optimizer_step(qa, [features[i] for i in idx], tcfg, opts, scheds, clip_params, device)

            _synchronize(device, step, tcfg.log_every)
            step_time = time.perf_counter() - t0
            train_time += step_time

            exposure = (step + 1) * tcfg.effective_batch_size
            rec = {"step": step + 1, "exposure": exposure, **stats}
            rec["step_time_s"] = step_time

            trace.event(
                "optimizer_step", **rec, training_items=[train_ex[i].id for i in idx], gpu_memory=gpu_memory(device)
            )

            if (step + 1) % tcfg.log_every == 0 or step == 0:
                _log(log_f, rec)

            if exposure % tcfg.eval_every != 0 and step != total_steps - 1:
                continue

            best, best_state = _score_exposure(
                qa,
                dev_ex,
                trajectory_rows,
                tcfg,
                trace,
                log_f,
                device,
                out_dir,
                save,
                exposure,
                step + 1,
                best,
                best_state,
            )

    if best is not None and best_state is not None:
        _save_checkpoint(best_state, Path(best["checkpoint"]), best["exposure"], trace)

    result = {
        "best": best,
        "train_time_s": train_time,
        "wall_time_s": time.perf_counter() - t_start,
        "peak_gpu_memory_bytes": peak_memory_bytes(device),
        "params": summary,
        "total_steps": total_steps,
    }

    return publish_training_result(
        result,
        out_dir,
        trace,
        bucket_id=bucket_id if best_state is not None else None,
        remove_local=tcfg.save == "none",
    )


def evaluate_dev(
    qa: QAModel,
    dev_ex: list[QAExample],
    tcfg: TrainConfig,
    exposure: int,
    step: int,
    trace: RunTrace,
    best: dict | None,
) -> dict:
    """Score the dev set and keep its per-item predictions in the trace.

    Args:
        qa: The ``QAModel`` being trained.
        dev_ex: Dev examples.
        tcfg: Training settings (evaluation batch size and generation budget).
        exposure: Training examples seen so far.
        step: Optimizer steps taken so far.
        trace: Trace of this training attempt.
        best: Dev summary selected so far. The trace records whether this one replaces it.

    Returns:
        ``exposure``, ``step``, ``n``, ``em``, and ``f1``.
    """
    start = time.perf_counter()
    with trace.predictions(f"dev/exposure_{exposure}.jsonl") as (path, save_batch):
        preds = generate_answers(qa, dev_ex, tcfg.eval_batch_size, tcfg.max_new_tokens, on_batch=save_batch)

    rec = {"exposure": exposure, "step": step, **summarize(preds)}

    trace.event(
        "dev_evaluation",
        **rec,
        selected_so_far=_is_better(rec, best),
        duration_s=time.perf_counter() - start,
        predictions=artifact(path),
        gpu_memory=gpu_memory(qa_device(qa)),
    )

    return rec


def evaluate_trajectory(
    qa: QAModel, rows: list[dict], batch_size: int, exposure: int, out_dir: Path, trace: RunTrace
) -> dict:
    """Score HellaSwag on the live weights without serializing them.

    Publishes ``eval/exposure_<N>/{hellaswag.jsonl,metrics.json}`` under
    ``out_dir``, the same layout as a checkpoint evaluation. The RNG state is
    forked so this evaluation does not change the training run.

    Args:
        qa: The ``QAModel`` being trained.
        rows: HellaSwag rows.
        batch_size: Context-ending pairs per forward pass.
        exposure: Training examples seen so far.
        out_dir: Run directory.
        trace: Trace of this training attempt.

    Returns:
        The published metrics: ``exposure``, ``hellaswag`` summary, ``source``, and ``trace``.
    """
    start = time.perf_counter()
    device = qa_device(qa)

    with (
        fork_device_rng(device),
        trace.predictions(f"trajectory/exposure_{exposure}/hellaswag.jsonl") as (path, save_batch),
    ):
        preds = hellaswag(qa, rows, batch_size, on_batch=save_batch)

    directory = out_dir / "eval" / f"exposure_{exposure}"
    publish_file(path, directory / "hellaswag.jsonl")

    summary = summarize_hellaswag(preds)
    metrics = {"exposure": exposure, "hellaswag": summary, "source": "live_training_weights", "trace": str(trace.path)}

    metrics_path = path.with_name("metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    publish_file(metrics_path, directory / "metrics.json")

    trace.event(
        "trajectory_evaluation",
        **metrics,
        predictions=artifact(path),
        duration_s=time.perf_counter() - start,
        gpu_memory=gpu_memory(device),
    )
    return metrics
