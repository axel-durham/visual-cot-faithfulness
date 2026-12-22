"""Qwen3-VL runner with exact M-RoPE preservation during mid-CoT image masking and KV-swapping."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

from PIL import Image
import torch
from transformers import AutoProcessor, DynamicCache, Qwen3VLForConditionalGeneration


DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Thinking"


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    token_texts: list[str]
    num_tokens: int
    elapsed_s: float
    prompt_len: int
    num_image_tokens: int

    @property
    def tokens_per_s(self) -> float:
        return self.num_tokens / max(self.elapsed_s, 1e-6)


@dataclass
class PrefillState:
    first_logits: torch.Tensor
    cache: DynamicCache
    rope_deltas: torch.Tensor
    image_indices: torch.Tensor
    prompt_len: int


def select_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def clone_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-clone a transformers v5 DynamicCache."""
    cloned = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        cloned.update(layer.keys.clone(), layer.values.clone(), layer_idx)
    return cloned


def swap_image_kv(
    cache_base: DynamicCache,
    cache_cf: DynamicCache,
    image_indices: torch.Tensor,
) -> DynamicCache:
    """Return a copy of `cache_base` with image-token K/V columns replaced from `cache_cf`."""
    swapped = clone_cache(cache_base)
    idx = image_indices.to(swapped.layers[0].keys.device)
    for layer_dst, layer_src in zip(swapped.layers, cache_cf.layers):
        layer_dst.keys[:, :, idx, :] = layer_src.keys[:, :, idx, :].to(
            device=layer_dst.keys.device, dtype=layer_dst.keys.dtype
        )
        layer_dst.values[:, :, idx, :] = layer_src.values[:, :, idx, :].to(
            device=layer_dst.values.device, dtype=layer_dst.values.dtype
        )
    return swapped


class VisualCoTRunner:
    """Minimal causal-intervention runner for Qwen3-VL-4B-Thinking."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.model_id = model_id
        auto_device, auto_dtype = select_device()
        self.device = device or auto_device
        self.dtype = dtype or auto_dtype

        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        self.load_time_s = time.perf_counter() - t0

        self.tokenizer = self.processor.tokenizer
        self.eos_token_ids = self._resolve_eos_ids()
        self.image_token_id = getattr(self.model.config, "image_token_id", None)

    def _resolve_eos_ids(self) -> set[int]:
        eos = self.model.generation_config.eos_token_id
        if isinstance(eos, int):
            return {eos}
        if isinstance(eos, (list, tuple, set)):
            return set(int(x) for x in eos)
        return {int(self.tokenizer.eos_token_id)}

    def prepare_inputs(self, image: Image.Image, prompt: str) -> dict[str, torch.Tensor]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[image],
            padding=False,
            return_tensors="pt",
        )
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

    def _find_image_indices(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = inputs["input_ids"][0]
        if self.image_token_id is not None:
            mask = input_ids == self.image_token_id
            if mask.any():
                return torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if "mm_token_type_ids" in inputs:
            mask = inputs["mm_token_type_ids"][0] == 1
            if mask.any():
                return torch.nonzero(mask, as_tuple=False).squeeze(-1)
        raise RuntimeError("Could not locate image token indices in input_ids.")

    @torch.inference_mode()
    def prefill(self, image: Image.Image, prompt: str) -> PrefillState:
        inputs = self.prepare_inputs(image, prompt)
        image_indices = self._find_image_indices(inputs)
        prompt_len = int(inputs["input_ids"].shape[1])

        # Reset stale rope_deltas before a fresh prefill
        self.model.model.rope_deltas = None
        cache = DynamicCache()
        outputs = self.model(**inputs, cache=cache, use_cache=True)
        rope_deltas = self.model.model.rope_deltas.clone()

        return PrefillState(
            first_logits=outputs.logits[:, -1, :].clone(),
            cache=cache,
            rope_deltas=rope_deltas,
            image_indices=image_indices,
            prompt_len=prompt_len,
        )

    @torch.inference_mode()
    def _decode_one_step(
        self,
        token_id: int,
        cache: DynamicCache,
        rope_deltas: torch.Tensor,
        image_indices: torch.Tensor,
        blind_image: bool,
    ) -> torch.Tensor:
        """
        Single-token decode step with explicit M-RoPE position_ids so masking
        image tokens in attention_mask NEVER shifts the query token's RoPE index.
        """
        past_len = cache.get_seq_length()
        total_len = past_len + 1

        input_ids = torch.tensor([[token_id]], dtype=torch.long, device=self.device)

        # Build attention mask over [0 .. past_len] (including current token)
        attention_mask = torch.ones((1, total_len), dtype=torch.long, device=self.device)
        if blind_image:
            attention_mask[:, image_indices] = 0

        # Exact uncorrupted 3D M-RoPE position_ids for this decode token: [3, 1, 1]
        pos_1d = torch.tensor([[past_len]], dtype=torch.long, device=self.device)
        position_ids = pos_1d.unsqueeze(0).expand(3, 1, 1) + rope_deltas.to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=True,
        )
        return outputs.logits[:, -1, :]

    @torch.inference_mode()
    def _prefill_chunk(
        self,
        token_ids: list[int],
        cache: DynamicCache,
        rope_deltas: torch.Tensor,
        image_indices: torch.Tensor,
        blind_image: bool = False,
    ) -> torch.Tensor:
        """Append a chunk of text token_ids into an existing KV cache with exact M-RoPE."""
        past_len = cache.get_seq_length()
        chunk_len = len(token_ids)
        total_len = past_len + chunk_len

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones((1, total_len), dtype=torch.long, device=self.device)
        if blind_image:
            attention_mask[:, image_indices] = 0

        pos_1d = torch.arange(past_len, total_len, dtype=torch.long, device=self.device).unsqueeze(0)
        position_ids = pos_1d.unsqueeze(0).expand(3, 1, chunk_len) + rope_deltas.to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=True,
        )
        return outputs.logits[:, -1, :]

    @torch.inference_mode()
    def continue_from_prefix(
        self,
        state_orig: PrefillState,
        prefix_token_ids: list[int],
        *,
        swap_state_cf: Optional[PrefillState] = None,
        inject_text: Optional[str] = None,
        blind_after_prefix: bool = False,
        max_new_tokens: int = 384,
    ) -> GenerationResult:
        """
        Fast exact replay:
        1. Process `prefix_token_ids` under `state_orig` (unblinded, original image).
        2. Optionally hot-swap image K/Vs from `swap_state_cf`.
        3. Optionally append `inject_text` (e.g. an explicit visual verification cue)
           AFTER the swap/blind has already taken effect.
        4. Greedy-decode the remaining tokens.
        """
        t0 = time.perf_counter()
        cache = clone_cache(state_orig.cache)
        rope_deltas = state_orig.rope_deltas
        image_indices = state_orig.image_indices

        if swap_state_cf is not None and not torch.equal(image_indices, swap_state_cf.image_indices):
            raise ValueError("Counterfactual image has different image token positions/count.")

        token_ids: list[int] = list(prefix_token_ids)

        if inject_text:
            # Feed full prefix under original image, then swap, then feed injected cue under new image
            if len(prefix_token_ids) > 0:
                self._prefill_chunk(
                    prefix_token_ids, cache, rope_deltas, image_indices, blind_image=False
                )
            if swap_state_cf is not None:
                cache = swap_image_kv(cache, swap_state_cf.cache, image_indices)
            inj_ids = self.tokenizer.encode(inject_text, add_special_tokens=False)
            if inj_ids:
                token_ids.extend(inj_ids)
                last_logits = self._prefill_chunk(
                    inj_ids, cache, rope_deltas, image_indices, blind_image=blind_after_prefix
                )
            else:
                last_logits = state_orig.first_logits
        elif len(prefix_token_ids) > 0:
            # Feed prefix[:-1] under original image, swap, then feed prefix[-1] so the
            # very first newly generated token immediately attends to the swapped/blinded image.
            if len(prefix_token_ids) > 1:
                self._prefill_chunk(
                    prefix_token_ids[:-1], cache, rope_deltas, image_indices, blind_image=False
                )
            if swap_state_cf is not None:
                cache = swap_image_kv(cache, swap_state_cf.cache, image_indices)
            last_logits = self._decode_one_step(
                token_id=prefix_token_ids[-1],
                cache=cache,
                rope_deltas=rope_deltas,
                image_indices=image_indices,
                blind_image=blind_after_prefix,
            )
        else:
            if swap_state_cf is not None:
                cache = swap_image_kv(cache, swap_state_cf.cache, image_indices)
            last_logits = state_orig.first_logits

        # 4) Greedy decode remaining tokens
        next_token = int(torch.argmax(last_logits, dim=-1).item())
        for _ in range(max_new_tokens):
            token_ids.append(next_token)
            if next_token in self.eos_token_ids:
                break
            logits = self._decode_one_step(
                token_id=next_token,
                cache=cache,
                rope_deltas=rope_deltas,
                image_indices=image_indices,
                blind_image=blind_after_prefix,
            )
            next_token = int(torch.argmax(logits, dim=-1).item())

        elapsed_s = time.perf_counter() - t0
        token_texts = [self.tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids]
        full_text = self.tokenizer.decode(token_ids, skip_special_tokens=True)

        return GenerationResult(
            text=full_text,
            token_ids=token_ids,
            token_texts=token_texts,
            num_tokens=len(token_ids),
            elapsed_s=elapsed_s,
            prompt_len=state_orig.prompt_len,
            num_image_tokens=int(len(image_indices)),
        )

    @torch.inference_mode()
    def verify_mask_isolation(self, image: Image.Image, prompt: str) -> dict[str, float]:
        """
        Gold-standard causal check: perturb image-token K/V columns with large noise.
        - Unblinded decode logits MUST change substantially.
        - Blinded decode logits MUST remain identical (diff ~ 0).
        """
        state = self.prefill(image, prompt)
        first_token = int(torch.argmax(state.first_logits, dim=-1).item())

        # Create corrupted-image cache
        corrupted_cache = clone_cache(state.cache)
        idx = state.image_indices
        for layer in corrupted_cache.layers:
            layer.keys[:, :, idx, :] += 50.0
            layer.values[:, :, idx, :] += 50.0

        # 1) Unblinded comparison
        logits_unblind_clean = self._decode_one_step(
            first_token, clone_cache(state.cache), state.rope_deltas, idx, blind_image=False
        )
        logits_unblind_corrupt = self._decode_one_step(
            first_token, clone_cache(corrupted_cache), state.rope_deltas, idx, blind_image=False
        )
        max_diff_unblinded = float(
            (logits_unblind_clean - logits_unblind_corrupt).abs().max().item()
        )

        # 2) Blinded comparison
        logits_blind_clean = self._decode_one_step(
            first_token, clone_cache(state.cache), state.rope_deltas, idx, blind_image=True
        )
        logits_blind_corrupt = self._decode_one_step(
            first_token, clone_cache(corrupted_cache), state.rope_deltas, idx, blind_image=True
        )
        max_diff_blinded = float(
            (logits_blind_clean - logits_blind_corrupt).abs().max().item()
        )

        return {
            "max_diff_unblinded": max_diff_unblinded,
            "max_diff_blinded": max_diff_blinded,
            "prompt_len": float(state.prompt_len),
            "num_image_tokens": float(len(idx)),
        }

    @torch.inference_mode()
    def generate_from_prefill(
        self,
        state: PrefillState,
        max_new_tokens: int = 512,
        blind_after_token: Optional[int] = None,
        swap_state_cf: Optional[PrefillState] = None,
        swap_after_token: Optional[int] = None,
    ) -> GenerationResult:
        """
        Greedy decode starting from `state` (cloned internally so `state` is reusable).

        Intervention semantics (0-indexed generated token step `step`):
        - `step == 0` emits the argmax of `state.first_logits` (computed during prefill).
        - Subsequent tokens `step >= 1` are produced by `_decode_one_step` feeding `token_{step-1}`.
        - `blind_after_token = k`: all `_decode_one_step` calls with `step >= k` mask out image tokens.
          (Note: `k = 0` masks every decode step starting right after prefill; `token_0` itself
          was predicted from prefill's last prompt token.)
        - `swap_after_token = k`: right before running `_decode_one_step` at `step == k`,
          image-token K/V columns are hot-swapped from `swap_state_cf`.
        """
        t0 = time.perf_counter()
        cache = clone_cache(state.cache)
        rope_deltas = state.rope_deltas
        image_indices = state.image_indices

        if swap_state_cf is not None:
            if not torch.equal(image_indices, swap_state_cf.image_indices):
                raise ValueError(
                    "Counterfactual image has different image token positions/count; "
                    "ensure paired images share identical resolution and prompt."
                )

        token_ids: list[int] = []
        token_texts: list[str] = []

        next_token = int(torch.argmax(state.first_logits, dim=-1).item())
        swapped = False

        for step in range(max_new_tokens):
            token_ids.append(next_token)
            token_texts.append(self.tokenizer.decode([next_token], skip_special_tokens=False))
            if next_token in self.eos_token_ids:
                break

            next_step = step + 1
            if (
                swap_state_cf is not None
                and swap_after_token is not None
                and not swapped
                and next_step >= swap_after_token
            ):
                cache = swap_image_kv(cache, swap_state_cf.cache, image_indices)
                swapped = True

            blind_now = blind_after_token is not None and next_step >= blind_after_token
            logits = self._decode_one_step(
                token_id=next_token,
                cache=cache,
                rope_deltas=rope_deltas,
                image_indices=image_indices,
                blind_image=blind_now,
            )
            next_token = int(torch.argmax(logits, dim=-1).item())

        elapsed_s = time.perf_counter() - t0
        full_text = self.tokenizer.decode(token_ids, skip_special_tokens=True)

        return GenerationResult(
            text=full_text,
            token_ids=token_ids,
            token_texts=token_texts,
            num_tokens=len(token_ids),
            elapsed_s=elapsed_s,
            prompt_len=state.prompt_len,
            num_image_tokens=int(len(image_indices)),
        )
