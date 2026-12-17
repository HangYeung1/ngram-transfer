"""Engram n-gram keys of QA prompts and their overlap with training."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, PreTrainedTokenizerBase

from ngram_transfer.data import (
    PROMPT_TEMPLATE,
    encode_train_example,
    format_prompt,
    read_jsonl,
    split_path,
    to_examples,
)
from ngram_transfer.memory import Engram, EngramConfig, build_compression_table, identity_compression, table_primes
from ngram_transfer.model import ModelConfig, load_tokenizer
from ngram_transfer.observability import read_json
from ngram_transfer.results import resolve_run
from ngram_transfer.train import example_order

COUNT_FIELDS = ("total", "unseen", "any_hit", "all_hit", "lookup_hits", "lookups")

NGram = tuple[int, tuple[int, ...]]


@dataclass
class Hashers:
    """A run's Engram hash functions, rebuilt without trained weights.

    Attributes:
        tokenizer: The model's tokenizer.
        config: Engram settings.
        compression: Token ID to compressed ID lookup table.
        pad_id: Original padding token ID.
        modules: Layer ID to an ``Engram`` used only for ``hash_ids``.
    """

    tokenizer: PreTrainedTokenizerBase
    config: EngramConfig
    compression: torch.Tensor
    pad_id: int
    modules: dict[int, Engram]

    @property
    def pad_compressed(self) -> int:
        """Compressed ID of the padding token."""
        return int(self.compression[self.pad_id])

    def rows(self, ids: torch.Tensor, valid: torch.Tensor) -> dict[int, torch.Tensor]:
        """Hash a batch into table rows for every layer.

        Args:
            ids: Original token IDs, [B, T].
            valid: False at padded positions, [B, T].

        Returns:
            Layer ID to row indices, [B, T, heads].
        """
        return {i: m.hash_ids(ids, valid, None)[0] for i, m in self.modules.items()}

    def keys(self, ids: list[int] | torch.Tensor) -> list[tuple[int, int, tuple[int, ...]]]:
        """List the compressed n-gram keys of one sequence.

        Args:
            ids: Original token IDs of the sequence.

        Returns:
            ``(position, order, compressed n-gram)`` per order at every position.
        """
        comp = self.compression[torch.as_tensor(ids)].tolist()
        return ngram_keys(comp, self.pad_compressed, self.config.max_ngram_size)


def encode(tok: PreTrainedTokenizerBase, question: str) -> tuple[list[int], list[bool]]:
    """Tokenize an evaluation prompt and mark the tokens that lie inside the question text.

    Args:
        tok: Tokenizer with offset mapping support.
        question: Question text.

    Returns:
        The token IDs and, per token, whether it lies inside the question.
    """
    prompt = format_prompt(question)
    q_start = PROMPT_TEMPLATE.index("{question}")
    q_end = q_start + len(question.strip())
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]

    # The first question token carries the separating space, so it starts one
    # character before the question text.
    in_q = [s >= q_start - 1 and e <= q_end and e > s for s, e in enc["offset_mapping"]]
    return ids, in_q


def ngram_keys(comp: list[int], pad: int, n_max: int) -> list[tuple[int, int, tuple[int, ...]]]:
    """List every n-gram ending at each position, padded at the sequence start.

    Args:
        comp: Compressed token IDs.
        pad: Compressed padding ID used before the start.
        n_max: Largest n-gram order. Orders 2 through ``n_max`` are listed.

    Returns:
        ``(position, order, n-gram tuple)`` in position, then order, order.
    """
    ext = [pad] * (n_max - 1) + comp
    out = []
    for t in range(len(comp)):
        for order in range(2, n_max + 1):
            out.append((t, order, tuple(ext[t + n_max - order : t + n_max])))
    return out


def is_question_ngram(in_q: list[bool], t: int, order: int) -> bool:
    """Check whether the n-gram ending at a position lies entirely inside the question.

    Args:
        in_q: Per token, whether it lies inside the question text, from ``encode``.
        t: Position of the n-gram's last token.
        order: N-gram order.

    Returns:
        True if the n-gram starts at or after position 0 and every token it spans
        is a question token.
    """
    return t + 1 >= order and all(in_q[t + 1 - order : t + 1])


def training_indices(n: int, exposure: int, seed: int) -> list[int] | range:
    """Return the distinct training examples seen up to an exposure.

    Repeated exposures cannot introduce new keys or table rows, so each
    example is listed once.

    Args:
        n: Number of training examples.
        exposure: Training examples seen.
        seed: Training seed, which fixes the example order.

    Returns:
        Sorted example indices.
    """
    if exposure >= n:
        return range(n)
    return sorted(set(example_order(n, exposure, seed)))


def load_hashers(model: dict) -> Hashers:
    """Rebuild a run's Engram hash functions from its model config.

    Hashing depends on the tokenizer, primes, and head count, not on the
    embedding width, so the tables are built with the smallest width.

    Args:
        model: The ``model`` section of a run config, with ``name`` and
            optional ``revision`` and ``engram``.

    Returns:
        The hash functions for every Engram layer.
    """
    revision = model.get("revision", "main")
    tok = load_tokenizer(ModelConfig(name=model["name"], revision=revision))
    vocab = AutoConfig.from_pretrained(model["name"], revision=revision).vocab_size

    ecfg = EngramConfig(**model.get("engram", {}))
    compress = build_compression_table(tok, vocab) if ecfg.compress_tokenizer else identity_compression(vocab)
    compression, comp_vocab = compress
    pad = tok.pad_token_id

    primes = table_primes(ecfg)
    hash_cfg = replace(ecfg, n_embed_per_ngram=ecfg.n_head_per_ngram)
    mods = {i: Engram(hash_cfg, i, 1, primes[i], compression, comp_vocab, pad) for i in ecfg.layer_ids}
    return Hashers(tok, ecfg, compression, pad, mods)


def exposed_rows(
    h: Hashers, examples: list, indices: list[int] | range, max_length: int
) -> tuple[dict[int, torch.Tensor], set[NGram]]:
    """Mark the table rows written by valid training tokens and collect training n-grams.

    Args:
        h: Hash functions.
        examples: All training examples.
        indices: Training examples seen.
        max_length: Training sequence length limit.

    Returns:
        Layer ID to a boolean row mask, and the set of ``(order, n-gram)`` keys.
    """
    exposed = {i: torch.zeros(m.embedding.num_embeddings, dtype=torch.bool) for i, m in h.modules.items()}
    seen: set[NGram] = set()

    for start in range(0, len(indices), 128):
        batch = [
            encode_train_example(h.tokenizer, examples[i], max_length)["input_ids"]
            for i in indices[start : start + 128]
        ]
        ids = torch.full((len(batch), max(map(len, batch))), h.pad_id, dtype=torch.long)
        valid = torch.zeros_like(ids, dtype=torch.bool)

        for j, seq in enumerate(batch):
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            valid[j, : len(seq)] = True
            seen.update((order, key) for _, order, key in h.keys(ids[j, : len(seq)]))

        for i, rows in h.rows(ids, valid).items():
            exposed[i][rows[valid]] = True
    return exposed, seen


def question_counts(h: Hashers, exposed: dict[int, torch.Tensor], seen: set[NGram], question: str) -> dict:
    """Count one question's unseen n-grams and their lookups into exposed rows.

    Args:
        h: Hash functions.
        exposed: Rows written during training, per layer.
        seen: Training n-gram keys.
        question: Question text.

    Returns:
        Counts for ``COUNT_FIELDS``.
    """
    cfg = h.config
    ids, in_q = encode(h.tokenizer, question)
    x = torch.tensor([ids], dtype=torch.long)
    lookups = h.rows(x, torch.ones_like(x, dtype=torch.bool))
    hits = torch.cat([exposed[i][lookups[i][0]] for i in h.modules], dim=-1)
    hits = hits.reshape(len(ids), len(h.modules), cfg.max_ngram_size - 1, cfg.n_head_per_ngram)

    counts = dict.fromkeys(COUNT_FIELDS, 0)
    for t, order, key in h.keys(x[0]):
        if not is_question_ngram(in_q, t, order):
            continue
        counts["total"] += 1
        if (order, key) in seen:
            continue

        matched = hits[t, :, order - 2]
        n = int(matched.sum())
        counts["unseen"] += 1
        counts["any_hit"] += int(n > 0)
        counts["all_hit"] += int(n == matched.numel())
        counts["lookup_hits"] += n
        counts["lookups"] += matched.numel()
    return counts


def summarize_counts(features: dict[str, dict]) -> dict:
    """Total per-question counts and compute hit rates.

    Args:
        features: Question ID to counts from ``question_counts``.

    Returns:
        Totals, lookup-level and n-gram-level hit rates (None when undefined),
        and the per-question ``items``.
    """
    totals = {k: sum(f[k] for f in features.values()) for k in COUNT_FIELDS}
    return {
        "counts": totals,
        "lookup_hit_rate": totals["lookup_hits"] / totals["lookups"] if totals["lookups"] else None,
        "any_hit_rate": totals["any_hit"] / totals["unseen"] if totals["unseen"] else None,
        "all_hit_rate": totals["all_hit"] / totals["unseen"] if totals["unseen"] else None,
        "items": features,
    }


@torch.no_grad()
def run_overlap(cfg: dict, exposure: int, sets: list[str] | tuple[str, ...], root: Path | None = None) -> dict:
    """Measure how often question n-gram lookups reach rows exposed to valid training tokens.

    Args:
        cfg: Run config with ``model`` and ``train`` sections.
        exposure: Training examples seen.
        sets: Evaluation set names.
        root: Split directory, or None for ``data/splits``.

    Returns:
        Exposure, training coverage, table occupancy per layer, and per-set summaries.
    """
    h = load_hashers(cfg["model"])
    train = cfg["train"]
    examples = to_examples(read_jsonl(train["train_path"]))
    indices = training_indices(len(examples), exposure, train["seed"])
    exposed, seen = exposed_rows(h, examples, indices, train["max_length"])

    report = {
        "exposure": exposure,
        "n_train_examples": len(indices),
        "distinct_train_ngrams": len(seen),
        "rows_per_layer": {i: len(mask) for i, mask in exposed.items()},
        "occupancy": {i: float(mask.float().mean()) for i, mask in exposed.items()},
        "sets": {},
    }

    for name in sets:
        rows = read_jsonl(split_path(name, root))
        features = {r["id"]: question_counts(h, exposed, seen, r["question"]) for r in rows}
        report["sets"][name] = summarize_counts(features)
    return report


def low_overlap_items(split: dict) -> tuple[list[str], float | None]:
    """Find the lowest-tercile questions by fraction of question n-grams seen in training.

    Args:
        split: One set from ``run_overlap``, with per-question ``items``.

    Returns:
        The low-overlap question IDs and the tercile cutoff (None if no question has n-grams).
    """
    seen_fraction = {i: 1 - f["unseen"] / f["total"] for i, f in split["items"].items() if f["total"]}
    if not seen_fraction:
        return [], None

    cutoff = float(np.quantile(list(seen_fraction.values()), 1 / 3))
    return [i for i, value in seen_fraction.items() if value <= cutoff], cutoff


def measurement_key(cfg: dict, exposure: int, n_train: int) -> tuple:
    """Identify the inputs that determine ``run_overlap`` for a run and exposure.

    Runs with the same model config that saw the same distinct training
    examples share one measurement. Once every example has been seen, the
    training seed no longer matters.

    Args:
        cfg: Run config with ``model`` and ``train`` sections.
        exposure: Training examples seen.
        n_train: Number of training examples.

    Returns:
        A hashable key.
    """
    train = cfg["train"]
    return (
        json.dumps(cfg["model"], sort_keys=True),
        train["train_path"],
        train["max_length"],
        min(exposure, n_train),
        train["seed"] if exposure < n_train else None,
    )


def table_diagnostics(
    groups: dict[str, list[Path]], canonical: tuple[str, int], sets: list[str]
) -> tuple[dict, dict[str, list[str]]]:
    """Measure table collisions for every run at its selected and final exposure.

    Args:
        groups: Group to run paths.
        canonical: ``(group, seed)`` whose final exposure defines the low-overlap questions.
        sets: Evaluation sets to measure.

    Returns:
        Group to seed to diagnostics, and set name to low-overlap question IDs.
    """
    report: dict = {}
    low_overlap: dict[str, list[str]] = {}
    cached: dict[tuple, dict] = {}

    for group, paths in groups.items():
        report[group] = {}
        for path in paths:
            run = resolve_run(path)
            cfg, result = read_json(run / "config.json"), read_json(run / "result.json")
            seed, final = cfg["train"]["seed"], cfg["train"]["exposure"]

            n_train = len(read_jsonl(cfg["train"]["train_path"]))
            diagnostics = {}
            for stage, exposure in (("selected", result["best"]["exposure"]), ("final", final)):
                key = measurement_key(cfg, exposure, n_train)
                if key not in cached:
                    cached[key] = run_overlap(cfg, exposure, sets)

                summary = cached[key]

                diagnostics[stage] = {k: v for k, v in summary.items() if k not in {"sets", "exposure"}}
                diagnostics[stage]["exposure"] = exposure
                diagnostics[stage]["sets"] = {
                    name: {k: v for k, v in s.items() if k != "items"} for name, s in summary["sets"].items()
                }

                if (group, seed) == canonical and stage == "final":
                    for name, split in summary["sets"].items():
                        low_overlap[name], cutoff = low_overlap_items(split)
                        diagnostics[stage]["sets"][name]["low_overlap_cutoff"] = cutoff
            report[group][seed] = {"params": result["params"], **diagnostics}
    return report, low_overlap
