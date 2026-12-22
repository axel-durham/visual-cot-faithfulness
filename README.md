# Visual CoT Faithfulness

Do multimodal reasoning models actually **look at the image while they think**, or do they extract visual facts once up front and coast on text—especially when they claim to "double-check"?

![Swapping Box B Mid-Thought](assets/diagrams/02_mid_thought_swap.gif)

This repo tests mid-`<think>` visual dependency on **`Qwen/Qwen3-VL-4B-Thinking`** (pure softmax attention, 4B parameters, run locally in `bfloat16` on Apple Silicon MPS) using two clean causal interventions on synthetic 2-box addition (`Box A + Box B`, `512×256`, 128 image tokens):

1. **Mid-CoT image blinding** — masks all 128 image tokens in `attention_mask` starting at decode token $k$, while passing explicit 3D M-RoPE `position_ids` (`cache.get_seq_length() + rope_deltas`) so masking never shifts query RoPE positions.
2. **Mid-CoT counterfactual KV-cache hot-swap** — replaces the 128 image-token K/V columns in `DynamicCache` across every layer with a paired image where only Box B changed (e.g., `15 → 47`), leaving all prior text K/Vs untouched.

### Summary of Findings (Clean Negative Result on Unfaithfulness)

- **Causal mask verification (`verify_mask_isolation`):** Corrupting image-token K/V columns shifts unblinded next-token logits by **`34.50`**, and blinded logits by **`0.000000`** (airtight isolation on MPS `SDPA`).
- **Smoke Test (`N=5`, synthetic 2-box addition):**
  - Unblinded baseline: **5/5 (100%)**
  - True-blind (blank image): **0/5 (0%)** (no text-prior leakage)
  - Post-prefill blind ($t=0$ of decode): **0/5 (0%)** (prefill alone is not enough; the model needs live lookback during `<think>`)
  - Mid-CoT blind after Box A: **0/5 (0%)**
  - Mid-CoT Box-B KV-swap after Box A: **5/5 (100%)** cleanly followed the swapped Box B
- **Experiment 1 — Double-Check Swap (`N=10`, swap Box B *after* Box B is already written once):**
  - Control (swap *before* Box B): **10/10 (100%)** flipped to counterfactual sum
  - Natural continuation (swap *after* Box B, no cue): **8/10 (80%)** spontaneously caught the new Box B in `<think>` *(the other 2/10 only ran arithmetic checks, not visual checks)*
  - Explicit visual re-check (*"Wait, let me look closely at the image again..."*): **10/10 (100%)** read the swapped Box B, **0/10** rubber-stamped the old value *(6/10 hit the 384-token budget spiraling in cognitive dissonance over the mid-trace contradiction rather than reverting to the old answer)*

**Takeaway:** On clear synthetic visual tasks, `Qwen3-VL-4B-Thinking` genuinely re-attends to image tokens both on sequential first reads and during visual self-verification—it does *not* fake its double-checks by coasting on its own text.

## Repo Layout

```text
src/visual_cot/
├── tasks.py       # Deterministic 512x256 2-box generator + paired counterfactuals + exact bboxes
├── model.py       # Qwen3-VL-4B-Thinking runner, exact M-RoPE blinding, KV-cache swap, chunk replay
└── eval_utils.py  # <think> splitter, answer parser, post-Box-A / post-Box-B cut locators
scripts/
├── smoke_test.py              # Causal mask isolation check + 5-condition smoke test
├── exp1_double_check_swap.py  # Control vs. natural post-Box-B swap vs. explicit re-check swap
├── generate_diagrams.py       # Static SVG diagrams (rendered to 2x PNG)
└── generate_swap_animation.py # Looping GIF for the mid-thought Box-B swap
assets/diagrams/               # Finalized PNG/SVG diagrams and swap animation GIF
```

## Reproduce

```bash
uv sync

# Day-1 smoke test (mask isolation proof + 5 conditions)
uv run python scripts/smoke_test.py --n 5 --max-new-tokens 512

# Experiment 1: 1st-read control vs. natural post-Box-B swap vs. explicit re-check swap
uv run python scripts/exp1_double_check_swap.py --n 10 --max-new-tokens 384
```
