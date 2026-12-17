"""Correctness checks for the added memory and training conditions, on a tiny random Qwen3."""

import copy
from collections.abc import Callable

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ngram_transfer.memory import Engram, EngramConfig, table_primes
from ngram_transfer.model import ModelConfig, QAModel
from ngram_transfer.train import make_optimizers

VOCAB = 300
PAD = 0


def tiny_lm(seed: int = 0) -> Qwen3ForCausalLM:
    """Build a seeded four-layer Qwen3.

    Args:
        seed: Torch seed used before construction.

    Returns:
        The model, in eval mode.
    """
    torch.manual_seed(seed)

    cfg = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        pad_token_id=PAD,
        eos_token_id=1,
        bos_token_id=None,
        tie_word_embeddings=True,
    )

    return Qwen3ForCausalLM(cfg).eval()


def tiny_engram_cfg() -> EngramConfig:
    """Return Engram settings sized for the tiny model.

    Returns:
        The configuration.
    """
    return EngramConfig(
        layer_ids=[1, 2],
        n_embed_per_ngram=32,
        n_head_per_ngram=2,
        table_size_per_head=[101, 89],
        compress_tokenizer=False,
    )


def make(arch: str, strategy: str, lm: Qwen3ForCausalLM | None = None) -> QAModel:
    """Build one condition on the tiny model, without a tokenizer.

    Args:
        arch: ``original``, ``engram``, or ``ffn``.
        strategy: ``full`` or ``lora``.
        lm: Backbone to reuse. A new one is built when omitted.

    Returns:
        The constructed model.
    """
    lm = lm if lm is not None else tiny_lm()
    cfg = ModelConfig(arch=arch, strategy=strategy, engram=tiny_engram_cfg(), lora_rank=4, lora_alpha=4)
    return QAModel(cfg, lm, tokenizer=None)


def randomize_additions(qa: QAModel, seed: int = 1) -> None:
    """Replace added-module weights with a seeded normal sample.

    Args:
        qa: Model whose additions are overwritten.
        seed: Generator seed.

    Raises:
        RuntimeError: If the model has no added modules.
    """
    additions = qa.additions
    if additions is None:
        raise RuntimeError("This helper is only for models with added modules")

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in additions.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)


def added_engrams(qa: QAModel) -> dict[str, Engram]:
    """Return the added Engram modules.

    Args:
        qa: Model built with the engram architecture.

    Returns:
        Modules keyed by layer id.

    Raises:
        RuntimeError: If the model has no added modules.
        TypeError: If an added module is not Engram.
    """
    additions = qa.additions
    if additions is None:
        raise RuntimeError("Expected added Engram modules")

    modules: dict[str, Engram] = {}
    for layer, module in additions.items():
        if not isinstance(module, Engram):
            raise TypeError(f"Layer {layer} is not Engram")
        modules[layer] = module
    return modules


def ids(B: int = 2, T: int = 9, seed: int = 3) -> torch.Tensor:
    """Draw token ids that avoid the pad id.

    Args:
        B: Batch size.
        T: Sequence length.
        seed: Generator seed.

    Returns:
        Integer tensor of shape ``[B, T]``.
    """
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, VOCAB, (B, T), generator=g)


CONDITIONS = [(a, s) for a in ["original", "engram", "ffn"] for s in ["full", "lora"]]


@pytest.mark.parametrize("arch,strategy", CONDITIONS)
def test_identity_at_init(arch: str, strategy: str) -> None:
    """At initialization, added memory does not change the backbone logits.

    Args:
        arch: ``original``, ``engram``, or ``ffn``.
        strategy: ``full`` or ``lora``.
    """
    base = tiny_lm()
    ref = copy.deepcopy(base)
    qa = make(arch, strategy, lm=base)
    x = ids()
    with torch.no_grad():
        out = qa.model(input_ids=x).logits
        exp = ref(input_ids=x).logits
    assert torch.allclose(out, exp, atol=1e-6)


@pytest.mark.parametrize("arch,strategy", CONDITIONS)
def test_trainable_sets(arch: str, strategy: str) -> None:
    """Added modules stay trainable, and LoRA freezes the backbone except its adapters.

    Args:
        arch: ``original``, ``engram``, or ``ffn``.
        strategy: ``full`` or ``lora``.
    """
    qa = make(arch, strategy)
    add = qa.addition_param_ids()

    for name, p in qa.model.named_parameters():
        if id(p) in add:
            assert p.requires_grad, name
        elif strategy == "lora":
            assert p.requires_grad == ("lora_" in name), name
        else:
            assert p.requires_grad, name

    groups = qa.param_groups()
    if arch == "engram":
        assert len(groups["tables"]) == 2
    else:
        assert groups["tables"] == []


def _step_loss(qa: QAModel, x: torch.Tensor) -> None:
    """Backpropagate next-token loss on ``x``.

    Args:
        qa: Model to train.
        x: Token ids, used as both input and labels.
    """
    out = qa.model(input_ids=x, labels=x)
    out.loss.backward()


def test_engram_gradient_path() -> None:
    """The value projection learns first, then the table, key, convolution, and backbone."""
    qa = make("engram", "full")
    x = ids()
    _step_loss(qa, x)
    for m in added_engrams(qa).values():
        grad = m.value_proj.weight.grad
        assert grad is not None and grad.abs().sum() > 0

    opt = make_optimizers(qa, lr=1e-2, addition_lr=1e-2, table_lr=1e-2, weight_decay=0.0)
    for o in opt:
        o.step()
        o.zero_grad(set_to_none=True)

    _step_loss(qa, x)
    for m in added_engrams(qa).values():
        g = m.embedding.weight.grad
        assert g is not None and g.is_sparse and g.coalesce().values().abs().sum() > 0

        key_grad = m.key_proj.weight.grad
        conv_grad = m.conv.weight.grad
        assert key_grad is not None and key_grad.abs().sum() > 0
        assert conv_grad is not None and conv_grad.abs().sum() > 0

    assert qa.lm.model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0


def test_lora_backbone_frozen_after_steps() -> None:
    """LoRA steps do not change the frozen backbone weight."""
    qa = make("engram", "lora")
    base_w = qa.lm.model.layers[0].self_attn.q_proj.base_layer.weight.detach().clone()
    opt = make_optimizers(qa, lr=1e-2, addition_lr=1e-2, table_lr=1e-2, weight_decay=0.0)

    x = ids()
    for _ in range(3):
        _step_loss(qa, x)
        for o in opt:
            o.step()
            o.zero_grad(set_to_none=True)

    assert torch.equal(base_w, qa.lm.model.layers[0].self_attn.q_proj.base_layer.weight)


def test_inactive_rows_unchanged_with_momentum() -> None:
    """SparseAdam leaves rows that are absent from the batch unchanged, even with momentum."""
    qa = make("engram", "full")
    randomize_additions(qa)
    opt = make_optimizers(qa, lr=1e-2, addition_lr=1e-2, table_lr=1e-2, weight_decay=0.0)
    x1, x2 = ids(seed=10), ids(seed=11)

    # step 1 builds momentum for rows used by x1
    _step_loss(qa, x1)
    for o in opt:
        o.step()
        o.zero_grad(set_to_none=True)

    m = added_engrams(qa)["1"]
    used1 = set(m.hash_ids(x1, torch.ones_like(x1, dtype=torch.bool), None)[0].flatten().tolist())
    used2 = set(m.hash_ids(x2, torch.ones_like(x2, dtype=torch.bool), None)[0].flatten().tolist())
    only1 = sorted(used1 - used2)
    assert only1

    before = m.embedding.weight.detach().clone()
    for _ in range(3):
        _step_loss(qa, x2)
        for o in opt:
            o.step()
            o.zero_grad(set_to_none=True)

    after = m.embedding.weight.detach()
    assert torch.equal(before[only1], after[only1])
    changed = sorted(used2)
    assert not torch.equal(before[changed], after[changed])


@pytest.mark.parametrize("arch", ["engram", "ffn"])
def test_cached_generation_matches_full_prefix(arch: str) -> None:
    """KV-cached generation matches a full forward over the same tokens.

    Args:
        arch: ``engram`` or ``ffn``.
    """
    qa = make(arch, "full")
    randomize_additions(qa)
    x = ids(B=2, T=6)

    with torch.no_grad():
        cached = qa.model.generate(
            x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=PAD
        )
        uncached = qa.model.generate(
            x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False, use_cache=False, pad_token_id=PAD
        )
        assert torch.equal(cached, uncached)

        # logits: incremental steps vs one full forward over the whole sequence
        full = qa.model(input_ids=cached).logits
        out = qa.model(input_ids=cached[:, :6], use_cache=True)
        cache = out.past_key_values
        steps = [out.logits]

        for t in range(6, cached.shape[1]):
            out = qa.model(input_ids=cached[:, t : t + 1], cache=cache, use_cache=True)
            cache = out.past_key_values
            steps.append(out.logits)
        inc = torch.cat(steps, dim=1)

    assert torch.allclose(inc, full, atol=1e-4)


@pytest.mark.parametrize("arch", ["original", "engram", "ffn"])
def test_left_padding_matches_unpadded(arch: str) -> None:
    """A left-padded sequence generates the same continuation as the unpadded sequence.

    Args:
        arch: ``original``, ``engram``, or ``ffn``.
    """
    qa = make(arch, "full")
    if qa.additions is not None:
        randomize_additions(qa)

    a = ids(B=1, T=7, seed=5)
    b = ids(B=1, T=4, seed=6)
    batch = torch.full((2, 7), PAD)
    mask = torch.zeros(2, 7, dtype=torch.long)
    batch[0], mask[0] = a[0], 1
    batch[1, 3:], mask[1, 3:] = b[0], 1

    with torch.no_grad():
        gen = qa.model.generate(batch, attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=PAD)
        solo = qa.model.generate(
            b, attention_mask=torch.ones_like(b), max_new_tokens=6, do_sample=False, pad_token_id=PAD
        )
    assert torch.equal(gen[1, 7:], solo[0, 4:])


def test_bypass_recovers_base_under_lora() -> None:
    """Bypassing Engram and disabling LoRA restores the untouched backbone."""
    base = tiny_lm()
    ref = copy.deepcopy(base)
    qa = make("engram", "lora", lm=base)
    randomize_additions(qa)

    with torch.no_grad():
        for n, p in qa.model.named_parameters():
            if "lora_B" in n:
                p.normal_()

    x = ids()
    with torch.no_grad():
        exp = ref(input_ids=x).logits
        assert not torch.allclose(qa.model(input_ids=x).logits, exp, atol=1e-4)

        with qa.bypass():
            # LoRA adapters still active: not the base model
            assert not torch.allclose(qa.model(input_ids=x).logits, exp, atol=1e-4)
            with qa.model.disable_adapter():
                assert torch.allclose(qa.model(input_ids=x).logits, exp, atol=1e-5)


def test_hashing_deterministic_and_primes_unique() -> None:
    """Table primes are unique, and the same tokens hash to the same rows."""
    cfg = tiny_engram_cfg()
    primes = table_primes(cfg)
    flat = [p for layer in primes.values() for heads in layer for p in heads]
    assert len(flat) == len(set(flat))

    a = added_engrams(make("engram", "full"))["1"]
    b = added_engrams(make("engram", "full"))["1"]
    x = ids()
    v = torch.ones_like(x, dtype=torch.bool)
    assert torch.equal(a.hash_ids(x, v, None)[0], b.hash_ids(x, v, None)[0])
    assert isinstance(a, Engram)


def test_ffn_control_matches_engram_size() -> None:
    """The feed-forward control has about as many parameters as Engram."""
    eng = make("engram", "full").param_summary()["added"]
    ffn = make("ffn", "full").param_summary()["added"]
    assert abs(eng - ffn) / eng < 0.02


@pytest.mark.parametrize(
    "build",
    [
        lambda: EngramConfig(max_ngram_size=1, n_embed_per_ngram=32, n_head_per_ngram=2, table_size_per_head=[101, 89]),
        lambda: EngramConfig(n_embed_per_ngram=32, n_head_per_ngram=2, table_size_per_head=[101]),
        lambda: EngramConfig(n_embed_per_ngram=33, n_head_per_ngram=2, table_size_per_head=[101, 89]),
    ],
)
def test_engram_config_rejects_inconsistent_shapes(build: Callable[[], EngramConfig]) -> None:
    """An inconsistent n-gram shape is rejected.

    Args:
        build: Constructor call that should fail.
    """
    with pytest.raises(ValueError):
        build()


def test_compression_requires_tokenizer() -> None:
    """Tokenizer compression cannot be built without a tokenizer."""
    cfg = ModelConfig(arch="engram", engram=EngramConfig(layer_ids=[1], compress_tokenizer=True))
    with pytest.raises(ValueError, match="requires a tokenizer"):
        QAModel(cfg, tiny_lm(), tokenizer=None)
