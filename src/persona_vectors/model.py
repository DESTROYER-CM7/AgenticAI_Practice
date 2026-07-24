"""Hugging Face model loading, formatting, activation extraction, and generation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import __version__ as transformers_version

from persona_vectors.data import ContrastivePair


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def choose_dtype(requested: str, device: torch.device) -> torch.dtype:
    values = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if requested != "auto":
        try:
            return values[requested]
        except KeyError as exc:
            raise ValueError(f"unknown dtype {requested!r}") from exc
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def _get_nested_attribute(value: Any, dotted_path: str) -> Any:
    current = value
    for part in dotted_path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def resolve_transformer_layers(model: nn.Module) -> Sequence[nn.Module]:
    """Find the decoder block stack across common Transformers architectures."""

    expected = getattr(model.config, "num_hidden_layers", None)
    common_paths = (
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
        "transformer.blocks",
        "model.transformer.h",
        "backbone.layers",
    )
    for path in common_paths:
        candidate = _get_nested_attribute(model, path)
        if isinstance(candidate, (nn.ModuleList, list, tuple)) and (
            expected is None or len(candidate) == expected
        ):
            return candidate

    candidates: list[tuple[str, nn.ModuleList]] = []
    for name, module in model.named_modules():
        if (
            isinstance(module, nn.ModuleList)
            and len(module) > 0
            and (expected is None or len(module) == expected)
        ):
            candidates.append((name, module))
    if len(candidates) == 1:
        return candidates[0][1]
    names = ", ".join(name for name, _ in candidates) or "none"
    raise ValueError(
        "could not uniquely resolve the transformer layer stack; "
        f"candidate ModuleLists: {names}"
    )


def parse_layers(specification: str | None, layer_count: int) -> list[int]:
    if specification is None or specification.strip().lower() == "all":
        return list(range(layer_count))
    layers: list[int] = []
    for raw_part in specification.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" in part:
            start_text, stop_text = part.split(":", maxsplit=1)
            start = int(start_text) if start_text else 0
            stop = int(stop_text) if stop_text else layer_count
            layers.extend(range(start, stop))
        else:
            layers.append(int(part))
    unique_layers = list(dict.fromkeys(layers))
    invalid = [layer for layer in unique_layers if layer < 0 or layer >= layer_count]
    if invalid:
        raise ValueError(
            f"layer(s) outside valid range 0..{layer_count - 1}: "
            + ", ".join(map(str, invalid))
        )
    if not unique_layers:
        raise ValueError("layer selection is empty")
    return unique_layers


@dataclass
class ModelSession:
    model_id: str
    model: nn.Module
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    max_length: int

    @classmethod
    def load(
        cls,
        model_id: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
        max_length: int = 1024,
        trust_remote_code: bool = False,
        revision: str | None = None,
    ) -> ModelSession:
        selected_device = choose_device(device)
        selected_dtype = choose_dtype(dtype, selected_device)
        common_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
        }
        if revision:
            common_kwargs["revision"] = revision
        tokenizer = AutoTokenizer.from_pretrained(model_id, **common_kwargs)
        model_kwargs = dict(common_kwargs)
        # Transformers 5 renamed torch_dtype to dtype; select the supported spelling.
        dtype_argument = (
            "dtype" if int(transformers_version.split(".", maxsplit=1)[0]) >= 5 else "torch_dtype"
        )
        model_kwargs[dtype_argument] = selected_dtype
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            **model_kwargs,
        )
        model.to(selected_device)
        model.eval()

        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token
            elif tokenizer.unk_token_id is not None:
                tokenizer.pad_token = tokenizer.unk_token
            else:
                raise ValueError("tokenizer has neither a pad, EOS, nor unknown token")
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        return cls(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            device=selected_device,
            dtype=selected_dtype,
            max_length=max_length,
        )

    @property
    def layer_stack(self) -> Sequence[nn.Module]:
        return resolve_transformer_layers(self.model)

    @property
    def layer_count(self) -> int:
        return len(self.layer_stack)

    @property
    def hidden_size(self) -> int:
        for attribute in ("hidden_size", "n_embd", "d_model"):
            value = getattr(self.model.config, attribute, None)
            if value is not None:
                return int(value)
        raise ValueError("could not infer hidden size from model config")

    @property
    def model_revision(self) -> str | None:
        return getattr(self.model.config, "_commit_hash", None)

    def _has_chat_template(self) -> bool:
        return bool(getattr(self.tokenizer, "chat_template", None))

    def format_pair(self, pair: ContrastivePair, completion: str) -> tuple[str, bool]:
        if self._has_chat_template():
            messages = [
                {"role": "user", "content": pair.context},
                {"role": "assistant", "content": completion},
            ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            return str(text), False
        return f"User: {pair.context}\nAssistant: {completion}", True

    def format_prompt(self, prompt: str) -> tuple[str, bool]:
        if self._has_chat_template():
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return str(text), False
        return f"User: {prompt}\nAssistant:", True

    def format_completed_exchange(self, prompt: str, response: str) -> tuple[str, bool]:
        pair = ContrastivePair(
            id="score",
            context=prompt,
            desirable=response,
            undesirable="not-used",
        )
        return self.format_pair(pair, response)

    def _tokenize(self, texts: list[str], *, add_special_tokens: bool) -> dict[str, Tensor]:
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=add_special_tokens,
        )
        return {key: value.to(self.device) for key, value in encoded.items()}

    @torch.inference_mode()
    def extract_activations(
        self,
        texts: list[str],
        *,
        candidate_layers: list[int] | None = None,
        batch_size: int = 4,
        pooling: str = "last",
        add_special_tokens: bool = True,
    ) -> Tensor:
        """Return CPU float32 activations shaped [examples, layers, hidden]."""

        if not texts:
            raise ValueError("texts cannot be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if pooling not in {"last", "mean"}:
            raise ValueError("pooling must be 'last' or 'mean'")
        candidate_layers = (
            list(range(self.layer_count)) if candidate_layers is None else candidate_layers
        )
        parse_layers(",".join(map(str, candidate_layers)), self.layer_count)

        collected: list[Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch = self._tokenize(
                texts[start : start + batch_size],
                add_special_tokens=add_special_tokens,
            )
            outputs = self.model(
                **batch,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) != self.layer_count + 1:
                actual = 0 if hidden_states is None else len(hidden_states)
                raise ValueError(
                    "model returned an unexpected hidden-state count: "
                    f"{actual}; expected {self.layer_count + 1}"
                )
            attention_mask = batch["attention_mask"]
            chosen: list[Tensor] = []
            for layer in candidate_layers:
                hidden = hidden_states[layer + 1]
                if pooling == "last":
                    positions = torch.arange(
                        attention_mask.shape[1], device=attention_mask.device
                    ).unsqueeze(0)
                    last_positions = (positions * attention_mask).argmax(dim=1)
                    pooled = hidden[
                        torch.arange(hidden.shape[0], device=hidden.device),
                        last_positions,
                    ]
                else:
                    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                chosen.append(pooled)
            stacked = torch.stack(chosen, dim=1)
            collected.append(stacked.detach().to(device="cpu", dtype=torch.float32))
        return torch.cat(collected, dim=0)

    def extract_pair_activations(
        self,
        pairs: Iterable[ContrastivePair],
        *,
        candidate_layers: list[int],
        batch_size: int,
        pooling: str,
    ) -> tuple[Tensor, Tensor]:
        pair_list = list(pairs)
        desirable_formatted = [
            self.format_pair(pair, pair.desirable) for pair in pair_list
        ]
        undesirable_formatted = [
            self.format_pair(pair, pair.undesirable) for pair in pair_list
        ]
        add_special_values = {
            add_special for _, add_special in desirable_formatted + undesirable_formatted
        }
        if len(add_special_values) != 1:
            raise ValueError("inconsistent tokenizer formatting mode")
        add_special_tokens = add_special_values.pop()
        desirable = self.extract_activations(
            [text for text, _ in desirable_formatted],
            candidate_layers=candidate_layers,
            batch_size=batch_size,
            pooling=pooling,
            add_special_tokens=add_special_tokens,
        )
        undesirable = self.extract_activations(
            [text for text, _ in undesirable_formatted],
            candidate_layers=candidate_layers,
            batch_size=batch_size,
            pooling=pooling,
            add_special_tokens=add_special_tokens,
        )
        return desirable, undesirable

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> str:
        text, add_special_tokens = self.format_prompt(prompt)
        batch = self._tokenize([text], add_special_tokens=add_special_tokens)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            generation_kwargs["do_sample"] = False
        generated = self.model.generate(**batch, **generation_kwargs)
        prompt_length = batch["input_ids"].shape[1]
        new_tokens = generated[0, prompt_length:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
