"""QA data: prompt format, JSONL files, tokenization, and batching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"

SPLIT_DIR = Path("data/splits")

SPLIT_FILES = {
    "triviaqa_train": "triviaqa_train.jsonl",
    "triviaqa_dev": "triviaqa_dev.jsonl",
    "triviaqa_test": "triviaqa_test.jsonl",
    "triviaqa_train_recall": "triviaqa_train_recall.jsonl",
    "nq": "nq_eval.jsonl",
    "hellaswag": "hellaswag_val.jsonl",
}


def split_path(name: str, root: Path | None = None) -> Path:
    """Return one split file.

    Args:
        name: Split name. ``nq`` is ``nq_eval.jsonl`` and ``hellaswag`` is
            ``hellaswag_val.jsonl``.
        root: Split directory, or None for ``data/splits``.

    Returns:
        The JSONL path.

    Raises:
        ValueError: If ``name`` is not a known split.
    """
    if name not in SPLIT_FILES:
        known = ", ".join(SPLIT_FILES)
        raise ValueError(f"Unknown split {name!r}. Known splits: {known}")
    return (SPLIT_DIR if root is None else root) / SPLIT_FILES[name]


def format_prompt(question: str) -> str:
    """Fill the shared QA prompt template.

    Args:
        question: Question text. Surrounding whitespace is stripped.

    Returns:
        The prompt, ending in ``"Answer:"`` with no trailing space.
    """
    return PROMPT_TEMPLATE.format(question=question.strip())


def fewshot_prefix(demos: list[dict]) -> str:
    """Format demonstrations in the training prompt format.

    Args:
        demos: Rows with ``question`` and ``answer`` keys.

    Returns:
        Each demonstration as prompt, space, and answer, followed by a blank line.
    """
    return "".join(f"{format_prompt(d['question'])} {d['answer'].strip()}\n\n" for d in demos)


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSON Lines file, skipping blank lines.

    Args:
        path: UTF-8 file to read.

    Returns:
        One dict per non-blank line.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    """Write rows as UTF-8 JSON Lines, creating parent directories.

    Args:
        path: File to write. An existing file is replaced.
        rows: JSON-serializable rows.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@dataclass
class QAExample:
    """One closed-book QA item.

    Attributes:
        id: Stable item ID from the source dataset.
        question: Question text.
        answer: Canonical answer, used as the training target.
        aliases: Every accepted answer, used for scoring.
    """

    id: str
    question: str
    answer: str
    aliases: list[str]


def to_examples(rows: list[dict]) -> list[QAExample]:
    """Convert split rows into examples.

    Args:
        rows: Rows with ``id``, ``question``, ``answer``, and ``aliases`` keys.

    Returns:
        One example per row, in order.
    """
    return [QAExample(r["id"], r["question"], r["answer"], r["aliases"]) for r in rows]


def encode_train_example(tokenizer: PreTrainedTokenizerBase, ex: QAExample, max_length: int) -> dict:
    """Tokenize prompt, space, answer, and EOS, with loss only on the answer and EOS.

    Args:
        tokenizer: Hugging Face tokenizer with ``eos_token_id``.
        ex: Example to encode.
        max_length: Truncation length in tokens.

    Returns:
        ``{"input_ids": [...], "labels": [...]}``, where prompt positions are -100.
    """
    prompt_ids = tokenizer(format_prompt(ex.question), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + ex.answer.strip(), add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]

    ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    return {"input_ids": ids, "labels": labels}


def collate_train(features: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad encoded examples into a training batch.

    Right padding leaves every real token's causal context unchanged.

    Args:
        features: Outputs of ``encode_train_example``.
        pad_id: Token ID for padded positions.

    Returns:
        ``input_ids``, ``attention_mask``, and ``labels`` tensors of shape [B, T];
        padded labels are -100.
    """
    T = max(len(f["input_ids"]) for f in features)
    B = len(features)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)

    for i, f in enumerate(features):
        n = len(f["input_ids"])
        input_ids[i, :n] = torch.tensor(f["input_ids"])
        labels[i, :n] = torch.tensor(f["labels"])
        mask[i, :n] = 1
    return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}


def collate_prompts(tokenizer: PreTrainedTokenizerBase, prompts: list[str]) -> dict[str, torch.Tensor]:
    """Tokenize and left-pad prompts for batched generation.

    Left padding puts every prompt's last token in the final position, where
    generation continues.

    Args:
        tokenizer: Hugging Face tokenizer with ``pad_token_id``.
        prompts: Prompt strings.

    Returns:
        ``input_ids`` and ``attention_mask`` tensors of shape [B, T].
    """
    enc = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    T = max(len(e) for e in enc)
    B = len(enc)
    input_ids = torch.full((B, T), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)

    for i, e in enumerate(enc):
        input_ids[i, T - len(e) :] = torch.tensor(e)
        mask[i, T - len(e) :] = 1
    return {"input_ids": input_ids, "attention_mask": mask}
