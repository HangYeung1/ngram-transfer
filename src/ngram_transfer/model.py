"""Build the experimental conditions: architecture x backbone adaptation."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from .device import parameter_device
from .memory import (
    Engram,
    EngramConfig,
    MemoryContext,
    ResidualFFN,
    build_compression_table,
    identity_compression,
    matched_ffn_size,
    table_primes,
)

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

ARCHES = ("original", "engram", "ffn")
STRATEGIES = ("full", "lora")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

AddedModule = Engram | ResidualFFN


@dataclass
class ModelConfig:
    """Which pretrained model and condition to build.

    Attributes:
        name: Hugging Face model ID.
        revision: Model commit or branch.
        arch: ``original``, ``engram``, or ``ffn``.
        strategy: ``full`` (train the backbone) or ``lora`` (freeze it, train adapters).
        lora_rank: LoRA rank.
        lora_alpha: LoRA scaling numerator.
        lora_targets: Backbone projection names that receive adapters.
        engram: Engram settings. They also set the layers and size of the FFN control.
        ffn_intermediate_size: FFN control width, or None to match Engram's
            parameter count at the same layer.
        gradient_checkpointing: Recompute activations in the backward pass.

    Raises:
        ValueError: If ``arch`` or ``strategy`` is not a known value.
    """

    name: str = "Qwen/Qwen3-0.6B-Base"
    revision: str = "main"

    arch: str = "original"
    strategy: str = "full"

    lora_rank: int = 32
    lora_alpha: int = 32
    lora_targets: list[str] = field(default_factory=lambda: list(LORA_TARGETS))

    engram: EngramConfig = field(default_factory=EngramConfig)
    ffn_intermediate_size: int | None = None

    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        """Build Engram settings from a mapping and reject an unknown condition.

        Raises:
            ValueError: If ``arch`` or ``strategy`` is not a known value.
        """
        if isinstance(self.engram, dict):
            self.engram = EngramConfig(**self.engram)
        if self.arch not in ARCHES:
            raise ValueError(f"model.arch must be one of {ARCHES}, got {self.arch!r}")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"model.strategy must be one of {STRATEGIES}, got {self.strategy!r}")


def _first(args: tuple, kwargs: dict, name: str, pos: int):
    """Find a forward argument passed either by keyword or by position.

    Args:
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.
        name: Keyword name.
        pos: Position when passed positionally.

    Returns:
        The argument, or None if it was not passed.
    """
    if name in kwargs:
        return kwargs[name]
    return args[pos] if len(args) > pos else None


class QAModel:
    """A causal LM plus optional added memory, set up for one condition.

    Added modules are attached before LoRA is applied, so PEFT never wraps them
    and they stay fully trainable under both strategies.

    Attributes:
        model: The module to train and call: the PEFT wrapper under LoRA, else ``lm``.
        lm: The underlying causal LM (inside the PEFT wrapper under LoRA).
        additions: Added modules keyed by layer index, or None for ``original``.
        ctx: Per-forward token context shared with the added modules.
    """

    def __init__(self, cfg: ModelConfig, lm: PreTrainedModel, tokenizer: PreTrainedTokenizerBase | None) -> None:
        """Attach added memory, install the token-context hook, and apply the training strategy.

        Args:
            cfg: Condition to build.
            lm: Pretrained Hugging Face causal LM. It is modified in place.
            tokenizer: Matching tokenizer, or None for a model that never tokenizes
                text. None requires ``engram.compress_tokenizer=False`` when memory
                is added.
        """
        self.cfg = cfg
        self._tokenizer = tokenizer
        self.lm = lm
        self.ctx = MemoryContext()
        self.additions: nn.ModuleDict | None = None
        self._added: list[AddedModule] = []
        self._hooks: list = []

        if cfg.arch != "original":
            self._attach_additions()
        self._install_context_hook()
        self.model = self._apply_strategy()

        if cfg.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if cfg.strategy == "lora":
                self.model.enable_input_require_grads()

    def _apply_strategy(self):
        """Wrap the LM in LoRA or unfreeze it, and keep added modules trainable.

        Returns:
            The PEFT model under LoRA, else the LM itself.
        """
        cfg = self.cfg
        if cfg.strategy == "lora":
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=0.0,
                target_modules=cfg.lora_targets,
                bias="none",
                task_type="CAUSAL_LM",
            )

            model = get_peft_model(self.lm, lora_cfg)
        else:
            model = self.lm
            for p in self.lm.parameters():
                p.requires_grad_(True)

        for module in self._added:
            for p in module.parameters():
                p.requires_grad_(True)
        return model

    def _build_module(
        self, layer_id: int, hidden: int, primes: list[list[int]], compression: torch.Tensor, comp_vocab: int
    ) -> AddedModule:
        """Create the added module for one layer.

        The FFN control is sized to match an Engram module built with the same settings.

        Args:
            layer_id: Decoder layer index.
            hidden: Width of the residual stream.
            primes: Engram table sizes for this layer.
            compression: Token ID to compressed ID lookup table.
            comp_vocab: Number of compressed IDs.

        Returns:
            An ``Engram`` for the ``engram`` architecture, else a ``ResidualFFN``.
        """
        engram = Engram(self.cfg.engram, layer_id, hidden, primes, compression, comp_vocab, self.pad_token_id)
        if self.cfg.arch == "engram":
            return engram

        n_params = sum(p.numel() for p in engram.parameters())
        size = self.cfg.ffn_intermediate_size or matched_ffn_size(n_params, hidden)
        return ResidualFFN(hidden, size)

    def _attach_additions(self) -> None:
        """Create one module per configured layer and hook it in before that layer.

        Raises:
            ValueError: If a configured layer does not exist in the LM, or
                tokenizer compression is enabled without a tokenizer.
        """
        lm, ecfg = self.lm, self.cfg.engram
        config = lm.config
        n_layers = config.num_hidden_layers
        for i in ecfg.layer_ids:
            if not 0 <= i < n_layers:
                raise ValueError(f"model.engram.layer_ids: layer {i} is outside 0..{n_layers - 1}")

        vocab = config.vocab_size
        if ecfg.compress_tokenizer:
            if self._tokenizer is None:
                raise ValueError("model.engram.compress_tokenizer requires a tokenizer")
            compression, comp_vocab = build_compression_table(self._tokenizer, vocab)
        else:
            compression, comp_vocab = identity_compression(vocab)
        primes = table_primes(ecfg)

        device = parameter_device(lm)
        modules = {
            str(i): self._build_module(i, config.hidden_size, primes[i], compression, comp_vocab)
            for i in ecfg.layer_ids
        }
        self.additions = nn.ModuleDict(modules).to(device)
        self._added = list(modules.values())
        lm.memory_additions = self.additions  # registers the parameters with the LM

        layers = lm.get_decoder().layers
        for key, module in modules.items():
            hook = self._make_layer_hook(module)
            self._hooks.append(layers[int(key)].register_forward_pre_hook(hook, with_kwargs=True))

    def _make_layer_hook(self, module: AddedModule):
        """Build the decoder-layer pre-hook for one added module.

        Args:
            module: Module whose output is added to the layer's input hidden states.

        Returns:
            A hook for ``register_forward_pre_hook(..., with_kwargs=True)``.
        """
        ctx = self.ctx

        def hook(_layer: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
            """Add the module's output to the layer's input hidden states.

            Args:
                _layer: Decoder layer (unused).
                args: Positional arguments of the layer call.
                kwargs: Keyword arguments of the layer call.

            Returns:
                None when the module is bypassed, else the updated ``(args, kwargs)``.
            """
            if not module.enabled:
                return None

            if args:
                hs = args[0]
                return (hs + module(hs, ctx),) + tuple(args[1:]), kwargs
            hs = kwargs["hidden_states"]
            kwargs = dict(kwargs, hidden_states=hs + module(hs, ctx))
            return args, kwargs

        return hook

    def _install_context_hook(self) -> None:
        """Record each LM call's token IDs, padding mask, and cache status in ``ctx``.

        A call continues a cached sequence when the KV cache already holds
        tokens. A new sequence resets every module's stored state.
        """
        ctx = self.ctx
        modules = self._added

        def hook(_lm: nn.Module, args: tuple, kwargs: dict) -> None:
            """Store the call's token IDs, valid-token mask, and cache status in ``ctx``.

            Args:
                _lm: Language model (unused).
                args: Positional arguments of the LM call.
                kwargs: Keyword arguments of the LM call.

            Raises:
                ValueError: If added modules exist and the call has no ``input_ids``.
            """
            input_ids = _first(args, kwargs, "input_ids", 0)
            if input_ids is None:
                if modules:
                    raise ValueError("Added memory requires input_ids (inputs_embeds unsupported)")
                return None

            mask = _first(args, kwargs, "attention_mask", 1)
            cache = kwargs.get("cache", kwargs.get("past_key_values"))
            T = input_ids.shape[1]
            past = cache.get_seq_length() if cache is not None and hasattr(cache, "get_seq_length") else 0
            if isinstance(mask, torch.Tensor) and mask.dim() == 2:
                valid = mask[:, -T:].bool()
            else:
                valid = torch.ones_like(input_ids, dtype=torch.bool)

            ctx.input_ids = input_ids
            ctx.valid = valid
            ctx.incremental = past > 0
            ctx.keep_state = bool(kwargs.get("use_cache")) or cache is not None
            if not ctx.incremental:
                for m in modules:
                    m.reset_state()
            return None

        self._hooks.append(self.lm.register_forward_pre_hook(hook, with_kwargs=True))

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """The tokenizer for prompts and generations.

        Raises:
            RuntimeError: If the model was built without a tokenizer.
        """
        if self._tokenizer is None:
            raise RuntimeError("this QAModel was built without a tokenizer")
        return self._tokenizer

    @property
    def pad_token_id(self) -> int:
        """Padding token ID: the tokenizer's, else the LM config's pad or first EOS ID.

        Raises:
            ValueError: If neither the tokenizer nor the LM config defines one.
        """
        tok = self._tokenizer
        if tok is not None and tok.pad_token_id is not None:
            return tok.pad_token_id

        pid = getattr(self.lm.config, "pad_token_id", None)
        if pid is None:
            pid = getattr(self.lm.config, "eos_token_id", None)
        if isinstance(pid, list):
            pid = pid[0] if pid else None
        if pid is None:
            raise ValueError("no pad or EOS token ID in the tokenizer or LM config")
        return pid

    @contextlib.contextmanager
    def bypass(self) -> Generator[None, None, None]:
        """Disable the added modules inside the block.

        Other adapted components, such as LoRA adapters and fine-tuned backbone
        weights, stay active. The previous state is restored on exit.

        Yields:
            None.
        """
        prev = [m.enabled for m in self._added]
        for m in self._added:
            m.enabled = False
        try:
            yield
        finally:
            for m, enabled in zip(self._added, prev, strict=True):
                m.enabled = enabled

    def addition_param_ids(self) -> set[int]:
        """Identify the added modules' parameters.

        Returns:
            The ``id()`` of every added-module parameter.
        """
        return {id(p) for m in self._added for p in m.parameters()}

    def param_groups(self) -> dict[str, list[torch.Tensor]]:
        """Split trainable parameters for the optimizers.

        Returns:
            ``backbone`` (full weights or LoRA adapters), ``addition_dense``
            (dense added parameters), and ``tables`` (Engram embedding tables).
        """
        tables: list[torch.Tensor] = [m.embedding.weight for m in self._added if isinstance(m, Engram)]
        table_ids = {id(t) for t in tables}
        dense_add: list[torch.Tensor] = [p for m in self._added for p in m.parameters() if id(p) not in table_ids]

        add_ids = self.addition_param_ids()
        backbone: list[torch.Tensor] = [p for p in self.model.parameters() if p.requires_grad and id(p) not in add_ids]
        return {"backbone": backbone, "addition_dense": dense_add, "tables": tables}

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Copy every trainable parameter to CPU.

        Returns:
            Parameter name to CPU tensor, for the names in ``self.model``.
        """
        return {n: p.detach().to(device="cpu", copy=True) for n, p in self.model.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Copy saved trainable parameters into the model.

        Args:
            state: Output of ``trainable_state_dict`` from the same condition.

        Raises:
            KeyError: If a trainable parameter is missing or a saved name is unknown.
        """
        params = dict(self.model.named_parameters())
        missing = [n for n, p in params.items() if p.requires_grad and n not in state]
        unexpected = [n for n in state if n not in params]
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

        with torch.no_grad():
            for n, t in state.items():
                params[n].copy_(t.to(params[n].device, params[n].dtype))

    def param_summary(self) -> dict[str, int]:
        """Count parameters.

        Returns:
            ``total``, ``trainable``, ``added`` (all added modules), ``table``
            (Engram tables), and ``backbone_trainable``.
        """
        params = list(self.model.parameters())
        groups = self.param_groups()

        return {
            "total": sum(p.numel() for p in params),
            "trainable": sum(p.numel() for p in params if p.requires_grad),
            "added": sum(p.numel() for m in self._added for p in m.parameters()),
            "table": sum(p.numel() for p in groups["tables"]),
            "backbone_trainable": sum(p.numel() for p in groups["backbone"]),
        }


def load_tokenizer(cfg: ModelConfig):
    """Load the model's tokenizer, using EOS as padding if it has no pad token.

    Args:
        cfg: Model name and revision.

    Returns:
        The Hugging Face tokenizer.

    Raises:
        ValueError: If no tokenizer is found for the model.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
    if tok is None:
        raise ValueError(f"no tokenizer for {cfg.name}")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def build_model(
    cfg: ModelConfig,
    device: str | torch.device = "cpu",
    lm: PreTrainedModel | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> QAModel:
    """Load the pretrained checkpoint in float32 and set up one condition.

    Args:
        cfg: Condition and pretrained model to build.
        device: Device for all weights.
        lm: Preloaded causal LM to use instead of downloading ``cfg.name``.
        tokenizer: Preloaded tokenizer to use instead of downloading it.

    Returns:
        The model, ready for training or evaluation.
    """
    from transformers import AutoModelForCausalLM

    if tokenizer is None:
        tokenizer = load_tokenizer(cfg)
    if lm is None:
        lm = AutoModelForCausalLM.from_pretrained(cfg.name, revision=cfg.revision, dtype=torch.float32)
    lm.to(device)
    return QAModel(cfg, lm, tokenizer)
