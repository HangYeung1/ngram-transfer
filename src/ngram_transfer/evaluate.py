"""Held-out QA generation, HellaSwag likelihood scoring, and latency."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from .data import QAExample, collate_prompts, format_prompt
from .device import parameter_device, release_cuda_cache, release_mps_cache, synchronize
from .scoring import extract_answer, score

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from .model import QAModel

BatchCallback = Callable[[list[dict]], None]


def autocast(device: torch.device | str) -> AbstractContextManager:
    """Return the mixed-precision context used for every forward pass.

    Args:
        device: Device the model runs on.

    Returns:
        bf16 autocast on CUDA and MPS, and a no-op context elsewhere.
    """
    device = torch.device(device)
    if device.type in {"cuda", "mps"}:
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def qa_device(qa: QAModel) -> torch.device:
    """Return the device holding the model's parameters.

    Args:
        qa: Model to inspect.

    Returns:
        The device of its first parameter.
    """
    return parameter_device(qa.model)


@contextlib.contextmanager
def eval_mode(model: torch.nn.Module) -> Generator[None, None, None]:
    """Put ``model`` in eval mode and restore its previous mode on exit.

    Args:
        model: Module to switch.

    Yields:
        None, while the model is in eval mode.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


@torch.no_grad()
def generate_answers(
    qa: QAModel,
    examples: list[QAExample],
    batch_size: int = 64,
    max_new_tokens: int = 16,
    prefix: str = "",
    *,
    on_batch: BatchCallback | None = None,
) -> list[dict]:
    """Answer questions by greedy decoding with the shared prompt and extraction.

    Args:
        qa: Model to evaluate.
        examples: Questions with accepted answers.
        batch_size: Questions per generation call.
        max_new_tokens: Generation budget per answer.
        prefix: Text prepended to every prompt, such as few-shot demonstrations
            from ``fewshot_prefix``.
        on_batch: Called with each completed batch of predictions.

    Returns:
        One scored prediction per example, in input order, with the question,
        aliases, extracted prediction, raw generation, generated token IDs,
        ``em``, and ``f1``.
    """
    out = []
    device = qa_device(qa)

    with eval_mode(qa.model):
        for i, start in enumerate(range(0, len(examples), batch_size)):
            predictions = _generate_batch(qa, examples[start : start + batch_size], max_new_tokens, prefix)
            out.extend(predictions)
            if on_batch:
                on_batch(predictions)
            if (i + 1) % 8 == 0:
                release_mps_cache(device)

    release_mps_cache(device)
    return out


def _generate_batch(qa: QAModel, batch: list[QAExample], max_new_tokens: int, prefix: str) -> list[dict]:
    """Generate and score answers for one batch.

    Args:
        qa: Model to evaluate.
        batch: Questions in this batch.
        max_new_tokens: Generation budget per answer.
        prefix: Text prepended to every prompt.

    Returns:
        One scored prediction per question, in order.
    """
    tok = qa.tokenizer
    device = qa_device(qa)
    enc = collate_prompts(tok, [prefix + format_prompt(e.question) for e in batch])
    enc = {k: v.to(device) for k, v in enc.items()}

    with autocast(device):
        gen = qa.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    decoded_ids = gen[:, enc["input_ids"].shape[1] :].tolist()
    texts = tok.batch_decode(decoded_ids, skip_special_tokens=True)

    return [_qa_prediction(ex, text, ids) for ex, text, ids in zip(batch, texts, decoded_ids, strict=True)]


def _qa_prediction(example: QAExample, generation: str, token_ids: list[int]) -> dict:
    """Build one question's prediction record from its generation.

    Args:
        example: Question with accepted answers.
        generation: Decoded generated text.
        token_ids: Generated token IDs, excluding the prompt.

    Returns:
        The question, aliases, extracted prediction, raw generation, generated
        token IDs, ``em``, and ``f1``.
    """
    pred = extract_answer(generation)

    return {
        "id": example.id,
        "question": example.question,
        "aliases": example.aliases,
        "prediction": pred,
        "raw": generation,
        "generated_token_ids": token_ids,
        **score(pred, example.aliases),
    }


def summarize(preds: list[dict]) -> dict[str, float]:
    """Average QA scores.

    Args:
        preds: Outputs of ``generate_answers``.

    Returns:
        ``n``, mean ``em``, and mean ``f1`` (0 for an empty list).
    """
    n = len(preds)
    return {
        "n": n,
        "em": sum(p["em"] for p in preds) / max(n, 1),
        "f1": sum(p["f1"] for p in preds) / max(n, 1),
    }


class _Pair(NamedTuple):
    """One (context, ending) pair to score."""

    row: int
    choice: int
    context_ids: list[int]
    ending_ids: list[int]
    ending_chars: int


@torch.no_grad()
def hellaswag(
    qa: QAModel, rows: list[dict], batch_size: int = 64, *, on_batch: BatchCallback | None = None
) -> list[dict]:
    """Score each ending by its conditional log-likelihood, raw and per character.

    Args:
        qa: Model to evaluate.
        rows: HellaSwag rows with ``id``, ``query``, ``choices``, and ``label``.
        batch_size: (context, ending) pairs per forward pass.
        on_batch: Called with the predictions of rows whose last ending was
            scored in each batch.

    Returns:
        One prediction per row, in input order, with every choice's
        log-likelihood, ``acc`` (raw), and ``acc_norm`` (per character).
    """
    device = qa_device(qa)
    release_cuda_cache(device)
    with eval_mode(qa.model):
        out = _score_hellaswag(qa, rows, batch_size, on_batch)
    release_mps_cache(device)
    return out


def _hellaswag_pairs(tok: PreTrainedTokenizerBase, rows: list[dict]) -> list[_Pair]:
    """Tokenize every (context, ending) pair, row by row and choice by choice.

    Args:
        tok: Tokenizer.
        rows: HellaSwag rows.

    Returns:
        The pairs, ordered so that each row's endings are consecutive.
    """
    pairs = []
    for ri, r in enumerate(rows):
        ctx_ids = tok(r["query"], add_special_tokens=False)["input_ids"]
        for ci, choice in enumerate(r["choices"]):
            cont = " " + choice
            pairs.append(_Pair(ri, ci, ctx_ids, tok(cont, add_special_tokens=False)["input_ids"], len(cont)))
    return pairs


def _pair_log_likelihoods(qa: QAModel, batch: list[_Pair]) -> list[float]:
    """Sum the log-probabilities of each pair's ending tokens given its context.

    Args:
        qa: Model to evaluate.
        batch: Pairs to score together, right-padded.

    Returns:
        One log-likelihood per pair, in order.
    """
    tok = qa.tokenizer
    device = qa_device(qa)

    seqs = [p.context_ids + p.ending_ids for p in batch]
    T = max(len(s) for s in seqs)
    ids = torch.full((len(batch), T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1

    ids, mask = ids.to(device), mask.to(device)
    with autocast(device):
        logits = qa.model(input_ids=ids, attention_mask=mask).logits

    # The logits at position t predict token t + 1. Cast only each ending slice
    # to fp32 so a large vocabulary does not allocate full-batch fp32 logits.
    out = []
    for i, p in enumerate(batch):
        start = len(p.context_ids) - 1
        ending_logits = logits[i, start : start + len(p.ending_ids)].float()
        logp = F.log_softmax(ending_logits, dim=-1)

        pos = torch.arange(len(p.ending_ids), device=device)
        target = torch.tensor(p.ending_ids, device=device)
        out.append(logp[pos, target].sum().item())

    return out


def _hellaswag_prediction(row: dict, scores: list[float], norm_scores: list[float]) -> dict:
    """Build one row's prediction record from its ending scores.

    Args:
        row: HellaSwag row.
        scores: Log-likelihood of each ending.
        norm_scores: Log-likelihood per character of each ending.

    Returns:
        The row, both predicted choices, every choice score, ``acc``, and ``acc_norm``.
    """
    pred = max(range(len(scores)), key=lambda j: scores[j])
    pred_norm = max(range(len(norm_scores)), key=lambda j: norm_scores[j])

    return {
        "id": row["id"],
        "label": row["label"],
        "pred": pred,
        "pred_norm": pred_norm,
        "query": row["query"],
        "choices": row["choices"],
        "choice_log_likelihoods": scores,
        "choice_log_likelihoods_normalized": norm_scores,
        "acc": float(pred == row["label"]),
        "acc_norm": float(pred_norm == row["label"]),
    }


def _score_hellaswag(qa: QAModel, rows: list[dict], batch_size: int, on_batch: BatchCallback | None) -> list[dict]:
    """Score all rows. ``hellaswag`` documents the scoring.

    Args:
        qa: Model to evaluate.
        rows: HellaSwag rows.
        batch_size: Pairs per forward pass.
        on_batch: Called with each batch's completed row predictions.

    Returns:
        One prediction per row, in input order.
    """
    pairs = _hellaswag_pairs(qa.tokenizer, rows)
    scores = [[0.0] * len(r["choices"]) for r in rows]
    norm_scores = [[0.0] * len(r["choices"]) for r in rows]
    out = []
    device = qa_device(qa)

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        predictions = []
        for p, ll in zip(batch, _pair_log_likelihoods(qa, batch), strict=True):
            scores[p.row][p.choice] = ll
            norm_scores[p.row][p.choice] = ll / p.ending_chars

            # Endings are consecutive, so a row is complete once its last ending is scored.
            if p.choice == len(scores[p.row]) - 1:
                predictions.append(_hellaswag_prediction(rows[p.row], scores[p.row], norm_scores[p.row]))

        out.extend(predictions)
        if on_batch and predictions:
            on_batch(predictions)
        release_mps_cache(device)
    return out


def summarize_hellaswag(preds: list[dict]) -> dict[str, float]:
    """Average HellaSwag accuracies.

    Args:
        preds: Outputs of ``hellaswag``.

    Returns:
        ``n``, mean ``acc``, and mean ``acc_norm`` (0 for an empty list).
    """
    n = len(preds)
    return {
        "n": n,
        "acc": sum(p["acc"] for p in preds) / max(n, 1),
        "acc_norm": sum(p["acc_norm"] for p in preds) / max(n, 1),
    }


@torch.no_grad()
def measure_latency(
    qa: QAModel, examples: list[QAExample], batch_size: int = 32, new_tokens: int = 16, repeats: int = 5
) -> dict:
    """Time greedy generation of exactly ``new_tokens`` tokens for one fixed batch.

    Args:
        qa: Model to time.
        examples: Prompt source. The first ``batch_size`` questions are used.
        batch_size: Maximum prompts per generation call.
        new_tokens: Tokens generated per prompt (minimum and maximum).
        repeats: Timed calls after one warmup call.

    Returns:
        ``batch_size`` (the number of prompts actually timed), ``new_tokens``,
        ``median_s``, ``min_s``, and every timed sample in ``samples_s``.

    Raises:
        ValueError: If ``examples`` is empty.
    """
    if not examples:
        raise ValueError("measure_latency needs at least one example")

    tok = qa.tokenizer
    device = qa_device(qa)
    prompts = [format_prompt(e.question) for e in examples[:batch_size]]
    enc = {k: v.to(device) for k, v in collate_prompts(tok, prompts).items()}

    def run() -> None:
        """Generate once for the batch and wait for the device to finish."""
        with autocast(device):
            qa.model.generate(
                **enc,
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )

        synchronize(device)

    times = []
    with eval_mode(qa.model):
        run()  # warmup
        for _ in range(repeats):
            t0 = time.perf_counter()
            run()
            times.append(time.perf_counter() - t0)

    ordered = sorted(times)
    return {
        "batch_size": len(prompts),
        "new_tokens": new_tokens,
        "median_s": ordered[len(ordered) // 2],
        "min_s": ordered[0],
        "samples_s": times,
    }
