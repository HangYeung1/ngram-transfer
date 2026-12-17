"""Engram n-gram memory, following the DeepSeek demo (Apache-2.0), and the matched feed-forward control."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass
class EngramConfig:
    """Shape and hashing settings for the Engram modules.

    Attributes:
        layer_ids: Decoder layers that receive a module.
        max_ngram_size: Largest n-gram order. Orders 2 through this value are used.
        n_embed_per_ngram: Embedding width per order, split across its heads.
        n_head_per_ngram: Hash heads per order, each with its own table.
        table_size_per_head: Starting point of the prime search for each
            order's table sizes, one entry per order.
        kernel_size: Width of the depthwise causal convolution.
        seed: Seed for the hash multipliers.
        compress_tokenizer: Merge token IDs whose normalized text is identical.

    Raises:
        ValueError: If ``max_ngram_size`` is below 2, ``table_size_per_head``
            does not have one entry per order, or ``n_embed_per_ngram`` is not
            divisible by ``n_head_per_ngram``.
    """

    layer_ids: list[int] = field(default_factory=lambda: [1, 14])
    max_ngram_size: int = 3
    n_embed_per_ngram: int = 256
    n_head_per_ngram: int = 4
    table_size_per_head: list[int] = field(default_factory=lambda: [31_000, 31_000])
    kernel_size: int = 4
    seed: int = 0
    compress_tokenizer: bool = True

    def __post_init__(self) -> None:
        """Reject an n-gram shape the tables cannot represent.

        Raises:
            ValueError: If ``max_ngram_size`` is below 2, ``table_size_per_head``
                does not have one entry per order, or ``n_embed_per_ngram`` is not
                divisible by ``n_head_per_ngram``.
        """
        if self.max_ngram_size < 2:
            raise ValueError(f"engram.max_ngram_size must be at least 2, got {self.max_ngram_size}")

        n_orders = self.max_ngram_size - 1
        if len(self.table_size_per_head) != n_orders:
            raise ValueError(
                f"engram.table_size_per_head needs {n_orders} entries (orders 2..{self.max_ngram_size}), "
                f"got {len(self.table_size_per_head)}"
            )

        if self.n_embed_per_ngram % self.n_head_per_ngram:
            raise ValueError(
                f"engram.n_embed_per_ngram ({self.n_embed_per_ngram}) must be divisible by "
                f"engram.n_head_per_ngram ({self.n_head_per_ngram})"
            )

    @property
    def head_dim(self) -> int:
        """Embedding width of one hash head."""
        return self.n_embed_per_ngram // self.n_head_per_ngram

    @property
    def embed_dim(self) -> int:
        """Width of the concatenated embeddings across all orders and heads."""
        return (self.max_ngram_size - 1) * self.n_embed_per_ngram


def _compression_normalizer():
    """Build the official demo's text normalizer for tokenizer compression.

    Whitespace runs collapse to one space, but a token that is only whitespace
    keeps a single space (via a private-use sentinel) instead of becoming empty.

    Returns:
        A ``tokenizers`` normalizer.
    """
    from tokenizers import Regex, normalizers

    folding = [normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase()]

    sentinel = "\ue000"
    whitespace = [
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ]
    return normalizers.Sequence(folding + whitespace)


def build_compression_table(tokenizer: PreTrainedTokenizerBase, vocab_size: int) -> tuple[torch.Tensor, int]:
    """Map original token IDs to canonical IDs (official demo procedure).

    Tokens whose decoded text normalizes to the same string share an ID.
    Tokens that decode to invalid UTF-8 keep their own ID, keyed by their raw
    token string. IDs beyond the tokenizer's length (embedding padding rows)
    each get a unique ID.

    Args:
        tokenizer: Hugging Face tokenizer.
        vocab_size: Model vocabulary size, which may exceed ``len(tokenizer)``.

    Returns:
        The lookup table of length ``max(vocab_size, len(tokenizer))`` and the
        compressed vocabulary size.
    """
    normalizer = _compression_normalizer()
    n_tok = len(tokenizer)
    texts = tokenizer.batch_decode([[i] for i in range(n_tok)], skip_special_tokens=False)
    key2new: dict[str, int] = {}
    table = np.empty(max(vocab_size, n_tok), dtype=np.int64)

    for tid, text in enumerate(texts):
        if "\ufffd" in text:
            key = "raw:" + str(tokenizer.convert_ids_to_tokens(tid))
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        table[tid] = key2new.setdefault(key, len(key2new))

    for tid in range(n_tok, len(table)):
        table[tid] = key2new.setdefault(f"<extra{tid}>", len(key2new))

    return torch.from_numpy(table), len(key2new)


def identity_compression(vocab_size: int) -> tuple[torch.Tensor, int]:
    """Return a lookup table that keeps every token ID.

    Args:
        vocab_size: Model vocabulary size.

    Returns:
        ``(arange(vocab_size), vocab_size)``.
    """
    return torch.arange(vocab_size, dtype=torch.long), vocab_size


def _is_prime(n: int) -> bool:
    """Test primality by trial division.

    Args:
        n: Integer to test.

    Returns:
        Whether ``n`` is prime.
    """
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2

    r = math.isqrt(n)
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def _next_prime(start: int, seen: set[int]) -> int:
    """Find the next unused prime.

    Args:
        start: Search starts above this value.
        seen: Primes already assigned to other tables.

    Returns:
        The smallest prime greater than ``start`` that is not in ``seen``.
    """
    n = start + 1
    while not (_is_prime(n) and n not in seen):
        n += 1
    return n


def table_primes(cfg: EngramConfig) -> dict[int, list[list[int]]]:
    """Choose a prime table size for every layer, order, and head.

    Within an order, each head's prime is the next one above the previous
    head's. Primes are unique across the whole model, so no two tables share a
    modulus.

    Args:
        cfg: Engram configuration.

    Returns:
        ``{layer_id: [[prime per head] per order]}``.
    """
    seen: set[int] = set()
    out: dict[int, list[list[int]]] = {}
    for layer_id in cfg.layer_ids:
        out[layer_id] = [
            _head_primes(cfg.table_size_per_head[order - 2], cfg.n_head_per_ngram, seen)
            for order in range(2, cfg.max_ngram_size + 1)
        ]
    return out


def _head_primes(size: int, n_heads: int, seen: set[int]) -> list[int]:
    """Choose consecutive unused primes for the heads of one order.

    Args:
        size: Target table size. The first prime is the smallest unused one at least this large.
        n_heads: Number of heads.
        seen: Primes already assigned. New primes are added in place.

    Returns:
        One prime per head, increasing.
    """
    start = size - 1
    heads = []
    for _ in range(n_heads):
        p = _next_prime(start, seen)
        seen.add(p)
        heads.append(p)
        start = p
    return heads


def layer_multipliers(cfg: EngramConfig, layer_id: int, compressed_vocab: int) -> torch.Tensor:
    """Draw one odd hash multiplier per n-gram position for a layer.

    Multipliers are bounded so that ``token * multiplier`` fits in int64.

    Args:
        cfg: Engram configuration (``seed`` and ``max_ngram_size``).
        layer_id: Layer index, mixed into the seed.
        compressed_vocab: Largest compressed token ID plus one.

    Returns:
        An int64 tensor of length ``max_ngram_size``.
    """
    max_long = np.iinfo(np.int64).max
    m_max = int(max_long // compressed_vocab)
    half_bound = max(1, m_max // 2)
    rng = np.random.default_rng(int(cfg.seed + 10007 * int(layer_id)))
    r = rng.integers(low=0, high=half_bound, size=(cfg.max_ngram_size,), dtype=np.int64)
    return torch.from_numpy(r * 2 + 1)


class MemoryContext:
    """Token IDs, padding, and cache status for the current forward pass.

    A forward pre-hook on the causal LM fills this, and every added module
    reads it, because decoder layers only receive hidden states.

    Attributes:
        input_ids: Token IDs of the current forward call, [B, T].
        valid: False at padded positions, [B, T].
        incremental: Whether this call continues a KV-cached sequence.
        keep_state: Whether modules should store state for the next incremental call.
    """

    def __init__(self) -> None:
        """Start with no forward call recorded."""
        self.input_ids: torch.Tensor | None = None
        self.valid: torch.Tensor | None = None
        self.incremental = False
        self.keep_state = False

    def tokens(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the current input IDs and validity mask.

        Returns:
            ``(input_ids, valid)`` for the current forward call.

        Raises:
            RuntimeError: If no forward call has set them.
        """
        if self.input_ids is None or self.valid is None:
            raise RuntimeError("Added memory called outside a model forward pass")
        return self.input_ids, self.valid


class RMSNorm(nn.Module):
    """Root-mean-square normalization computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Create the scale parameter.

        Args:
            dim: Size of the normalized last dimension.
            eps: Added to the mean square for stability.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` over its last dimension and return it in its input dtype.

        Args:
            x: Input of shape [..., dim].

        Returns:
            The scaled, normalized tensor.
        """
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(x.dtype)


class Engram(nn.Module):
    """Hashed n-gram memory for one decoder layer.

    See the module docstring for the computation and its deviations from the
    official demo.

    Attributes:
        enabled: When False, the layer hook skips this module (memory bypass).
    """

    compression: torch.Tensor
    multipliers: torch.Tensor
    moduli: torch.Tensor
    offsets: torch.Tensor

    def __init__(
        self,
        cfg: EngramConfig,
        layer_id: int,
        hidden_size: int,
        primes: list[list[int]],
        compression: torch.Tensor,
        compressed_vocab: int,
        pad_id: int,
    ) -> None:
        """Build one layer's tables, projections, and convolution.

        Args:
            cfg: Engram configuration.
            layer_id: Decoder layer this module feeds. It also seeds the hash multipliers.
            hidden_size: Width of the residual stream.
            primes: Table sizes for this layer, ``[[prime per head] per order]``.
            compression: Token ID to compressed ID lookup table.
            compressed_vocab: Number of compressed IDs.
            pad_id: Original token ID used for padding and positions before the start.
        """
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.enabled = True

        flat_primes = [p for heads in primes for p in heads]
        offsets = [0]
        for p in flat_primes[:-1]:
            offsets.append(offsets[-1] + p)

        self.register_buffer("compression", compression.clone(), persistent=False)
        self.register_buffer("multipliers", layer_multipliers(cfg, layer_id, compressed_vocab), persistent=False)
        self.register_buffer("moduli", torch.tensor(flat_primes, dtype=torch.long), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.pad_compressed = int(compression[pad_id])

        self.embedding = nn.Embedding(sum(flat_primes), cfg.head_dim, sparse=True)
        self.key_proj = nn.Linear(cfg.embed_dim, hidden_size)
        self.value_proj = nn.Linear(cfg.embed_dim, hidden_size)
        self.key_norm = RMSNorm(hidden_size)
        self.query_norm = RMSNorm(hidden_size)

        self.dilation = cfg.max_ngram_size
        self.conv_context = (cfg.kernel_size - 1) * self.dilation
        self.conv_norm = RMSNorm(hidden_size, eps=1e-5)

        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=cfg.kernel_size,
            groups=hidden_size,
            bias=False,
            dilation=self.dilation,
        )

        nn.init.normal_(self.embedding.weight, std=1.0)
        nn.init.zeros_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)
        nn.init.zeros_(self.conv.weight)

        self._ids_tail: torch.Tensor | None = None
        self._value_tail: torch.Tensor | None = None

    def hash_ids(
        self, input_ids: torch.Tensor, valid: torch.Tensor, prev: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hash every n-gram ending at each position into table rows.

        Args:
            input_ids: Original token IDs, [B, T].
            valid: False at padded positions, which hash as the pad ID, [B, T].
            prev: Compressed IDs of the previous ``max_ngram_size - 1`` tokens
                from a cached prefix, or None at the sequence start.

        Returns:
            Row indices into ``embedding`` of shape [B, T, heads], ordered by
            order then head, and the last ``max_ngram_size - 1`` compressed IDs
            for the next incremental call.
        """
        n_prev = self.cfg.max_ngram_size - 1
        comp = self.compression[input_ids]
        comp = torch.where(valid, comp, torch.full_like(comp, self.pad_compressed))
        if prev is None:
            prev = torch.full((comp.shape[0], n_prev), self.pad_compressed, dtype=comp.dtype, device=comp.device)

        # shifted[k][:, t] is the token k positions before t.
        ext = torch.cat([prev, comp], dim=1)
        T = comp.shape[1]
        shifted = [ext[:, n_prev - k : n_prev - k + T] for k in range(self.cfg.max_ngram_size)]

        hashes = []
        h = 0

        for order in range(2, self.cfg.max_ngram_size + 1):
            mix = shifted[0] * self.multipliers[0]
            for k in range(1, order):
                mix = torch.bitwise_xor(mix, shifted[k] * self.multipliers[k])
            for _ in range(self.cfg.n_head_per_ngram):
                hashes.append(torch.remainder(mix, self.moduli[h]))
                h += 1

        idx = torch.stack(hashes, dim=-1) + self.offsets
        return idx, ext[:, -n_prev:]

    def reset_state(self) -> None:
        """Forget the cached tails from a previous sequence."""
        self._ids_tail = None
        self._value_tail = None

    def forward(self, hidden_states: torch.Tensor, ctx: MemoryContext) -> torch.Tensor:
        """Compute the memory update to add to the residual stream.

        Args:
            hidden_states: Residual stream entering the decoder layer, [B, T, hidden].
            ctx: Current token IDs, padding, and cache status.

        Returns:
            The update, [B, T, hidden]. Values at padded positions are zeroed
            before the convolution.

        Raises:
            RuntimeError: If an incremental call has no stored state.
        """
        input_ids, valid = ctx.tokens()
        prev_ids = self._ids_tail if ctx.incremental else None
        prev_vals = self._value_tail if ctx.incremental else None
        if ctx.incremental and prev_ids is None:
            raise RuntimeError("Incremental Engram step without stored state")

        idx, ids_tail = self.hash_ids(input_ids, valid, prev_ids)
        emb = self.embedding(idx).flatten(-2)  # [B, T, embed_dim]
        value = self._gated_value(hidden_states, emb) * valid.unsqueeze(-1).float()

        # The convolution sees the last (kernel - 1) * dilation values of the cached prefix.
        if prev_vals is None:
            B = hidden_states.shape[0]
            prev_vals = value.new_zeros(B, self.conv_context, self.hidden_size)
        ext = torch.cat([prev_vals.to(value.dtype), value], dim=1)
        x = self.conv_norm(ext).transpose(1, 2)  # [B, C, context + T]
        y = F.silu(self.conv(x.to(self.conv.weight.dtype))).transpose(1, 2).float()
        out = value + y

        if ctx.keep_state:
            self._ids_tail = ids_tail.detach()
            self._value_tail = ext[:, -self.conv_context :].detach()
        return out.to(hidden_states.dtype)

    def _gated_value(self, hidden_states: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Project embeddings to values, scaled by a gate from hidden-state and key similarity.

        The gate is ``sigmoid(signed_sqrt(<RMSNorm(h), RMSNorm(k)> / sqrt(hidden)))``.

        Args:
            hidden_states: Residual stream, [B, T, hidden].
            emb: Concatenated n-gram embeddings, [B, T, embed_dim].

        Returns:
            Gated values in float32, [B, T, hidden].
        """
        key = self.key_proj(emb.to(self.key_proj.weight.dtype))
        q = self.query_norm(hidden_states)
        k = self.key_norm(key)

        gate = (q.float() * k.float()).sum(-1) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gate = gate.sigmoid().unsqueeze(-1)
        return gate * self.value_proj(emb.to(self.value_proj.weight.dtype)).float()


class ResidualFFN(nn.Module):
    """SwiGLU residual block with a zero-initialized output projection.

    It sits at the same layers as Engram with about the same added parameter
    count, but every token's update comes from dense computation on its hidden
    state instead of an n-gram lookup.

    Attributes:
        enabled: When False, the layer hook skips this module (memory bypass).
    """

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        """Create the norm and the zero-initialized output projection.

        Args:
            hidden_size: Width of the residual stream.
            intermediate_size: SwiGLU hidden width.
        """
        super().__init__()
        self.enabled = True
        self.norm = RMSNorm(hidden_size)
        self.w_in = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w_gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w_out = nn.Linear(intermediate_size, hidden_size, bias=False)
        nn.init.zeros_(self.w_out.weight)

    def reset_state(self) -> None:
        """Do nothing. The block keeps no state between calls."""

    def forward(self, hidden_states: torch.Tensor, ctx: MemoryContext) -> torch.Tensor:
        """Compute the update to add to the residual stream.

        Args:
            hidden_states: Residual stream entering the decoder layer, [B, T, hidden].
            ctx: Current padding mask.

        Returns:
            The update, [B, T, hidden], zero at padded positions.
        """
        _, valid = ctx.tokens()
        x = self.norm(hidden_states).to(self.w_in.weight.dtype)
        out = self.w_out(F.silu(self.w_gate(x)) * self.w_in(x))
        out = out * valid.unsqueeze(-1).to(out.dtype)
        return out.to(hidden_states.dtype)


def matched_ffn_size(n_params: int, hidden_size: int) -> int:
    """Choose the SwiGLU width that gives about ``n_params`` parameters.

    Args:
        n_params: Target parameter count, including the norm weight.
        hidden_size: Width of the residual stream.

    Returns:
        The intermediate size, at least 1.
    """
    return max(1, round((n_params - hidden_size) / (3 * hidden_size)))
