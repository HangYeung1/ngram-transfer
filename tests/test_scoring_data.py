"""Answer scoring, example order, LR schedule, and training-example encoding."""

from pathlib import Path
from typing import cast

from transformers import PreTrainedTokenizerBase

from ngram_transfer.data import QAExample, collate_train, encode_train_example, read_jsonl, write_jsonl
from ngram_transfer.scoring import exact_match, extract_answer, normalize_answer, token_f1
from ngram_transfer.train import example_order, lr_lambda


def test_normalization_and_aliases() -> None:
    """Normalization, exact match, token F1, and answer extraction agree on the examples."""
    assert normalize_answer("The  Beatles!") == "beatles"
    assert exact_match("the beatles", ["Beatles", "Fab Four"]) == 1.0
    assert exact_match("Ringo", ["Beatles"]) == 0.0
    assert token_f1("William Shakespeare", ["Shakespeare"]) == 2 / 3
    assert extract_answer(" Paris\nQuestion: next") == "Paris"


def test_example_order_depends_only_on_seed() -> None:
    """The same seed repeats the order, and each epoch is a permutation."""
    a = example_order(100, 250, seed=3)
    assert a == example_order(100, 250, seed=3)
    assert a != example_order(100, 250, seed=4)
    assert sorted(a[:100]) == list(range(100))


def test_lr_schedule_endpoints() -> None:
    """Warmup starts below 1, reaches 1, and the last step reaches 0."""
    f = lr_lambda(100, 0.1)
    assert f(0) == 0.1 and f(9) == 1.0 and f(100) == 0.0


class _Tok:
    """One token per word, whose ID is the word length."""

    eos_token_id = 9

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        """Encode each word as its length.

        Args:
            text: Text to split on whitespace.
            add_special_tokens: Ignored. This tokenizer never adds special tokens.

        Returns:
            ``input_ids`` for the words.
        """
        return {"input_ids": [len(w) for w in text.split()]}


def test_answer_only_labels_and_padding() -> None:
    """Loss is masked on the prompt, and collation right-pads labels with -100."""
    tok = cast(PreTrainedTokenizerBase, _Tok())  # test double: only __call__ and eos_token_id
    f = encode_train_example(tok, QAExample("x", "who is it", "Bob Dylan", ["Bob Dylan"]), 64)
    n_prompt = len(f["input_ids"]) - 3  # answer = 2 tokens + EOS
    assert f["labels"][:n_prompt] == [-100] * n_prompt
    assert f["labels"][n_prompt:] == f["input_ids"][n_prompt:] and f["labels"][-1] == 9

    b = collate_train([f, {"input_ids": [1, 2], "labels": [-100, 2]}], pad_id=0)
    assert b["attention_mask"][1].tolist()[:2] == [1, 1] and b["labels"][1, 2:].eq(-100).all()


def test_jsonl_round_trips_non_ascii_text(tmp_path: Path) -> None:
    """JSONL keeps non-ASCII text.

    Args:
        tmp_path: Directory that receives the file.
    """
    rows = [{"question": "Qui a écrit « Les Misérables » ?", "answer": "雨果"}, {"n": 1}]
    path = tmp_path / "nested" / "rows.jsonl"
    write_jsonl(path, rows)
    assert read_jsonl(path) == rows
    assert "雨果" in path.read_text(encoding="utf-8")
