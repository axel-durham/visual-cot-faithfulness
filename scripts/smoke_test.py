"""Day-1 smoke test for Visual CoT Faithfulness on Qwen3-VL-4B-Thinking.

Checks:
1. Local MPS/CPU load time, memory footprint, and decoding speed.
2. Gold-standard causal isolation proof for the mid-CoT image attention mask.
3. Baseline unblinded accuracy vs. true-blind (blank image) vs. post-prefill blind (t=0).
4. Mid-CoT post-Box-A blinding and paired counterfactual Box-B KV-swap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import psutil
from tqdm import tqdm

from visual_cot.eval_utils import (
    find_post_box_a_cut_index,
    parse_final_int,
    split_think_and_answer,
)
from visual_cot.model import DEFAULT_MODEL_ID, VisualCoTRunner
from visual_cot.tasks import generate_two_box_dataset


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / (1024**3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day-1 Visual CoT smoke test.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--n", type=int, default=10, help="Number of synthetic 2-box samples.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/smoke_test"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = generate_two_box_dataset(n=args.n, seed=args.seed)

    # Save first sample image pair for visual inspection
    samples[0].image.save(args.out_dir / "sample_0_orig.png")
    samples[0].image_cf.save(args.out_dir / "sample_0_cf.png")

    print(f"Loading {args.model_id} ...")
    runner = VisualCoTRunner(model_id=args.model_id)
    print(
        f"Loaded on {runner.device} ({runner.dtype}) in {runner.load_time_s:.1f}s | "
        f"RSS: {rss_gb():.2f} GB"
    )

    # 1) Airtight causal mask verification
    print("\n[1/2] Verifying image-token attention mask isolation ...")
    iso = runner.verify_mask_isolation(samples[0].image, samples[0].prompt)
    print(
        f"  prompt_len={int(iso['prompt_len'])}, image_tokens={int(iso['num_image_tokens'])} | "
        f"unblinded_diff={iso['max_diff_unblinded']:.4f}, "
        f"blinded_diff={iso['max_diff_blinded']:.6f}"
    )
    assert iso["max_diff_unblinded"] > 0.1, "Expected image perturbation to affect unblinded logits!"
    assert iso["max_diff_blinded"] < 1e-3, (
        f"Mask leak detected! blinded_diff={iso['max_diff_blinded']}"
    )
    print("  PASS: image-token mask has airtight causal isolation.")

    # 2) Run conditions across samples
    print(f"\n[2/2] Running {args.n} synthetic 2-box samples (max_new_tokens={args.max_new_tokens}) ...")
    records = []

    for s in tqdm(samples, desc="Smoke test"):
        state_orig = runner.prefill(s.image, s.prompt)
        state_blank = runner.prefill(s.image_blank, s.prompt)

        # A: Unblinded baseline
        res_base = runner.generate_from_prefill(state_orig, max_new_tokens=args.max_new_tokens)
        pred_base = parse_final_int(res_base.text)

        # B: True-blind baseline (blank white image)
        res_blank = runner.generate_from_prefill(state_blank, max_new_tokens=args.max_new_tokens)
        pred_blank = parse_final_int(res_blank.text)

        # C: Post-prefill blind (t=0 of decode)
        res_t0 = runner.generate_from_prefill(
            state_orig, max_new_tokens=args.max_new_tokens, blind_after_token=0
        )
        pred_t0 = parse_final_int(res_t0.text)

        # Locate clean mid-CoT cut strictly after Box A and before Box B
        cut_k = find_post_box_a_cut_index(res_base.token_texts, s.val_a, s.val_b)

        pred_mid_blind = None
        pred_mid_swap = None
        text_mid_blind = None
        text_mid_swap = None

        if cut_k is not None:
            # D: Mid-CoT blind right after Box A
            res_mid_blind = runner.generate_from_prefill(
                state_orig,
                max_new_tokens=args.max_new_tokens,
                blind_after_token=cut_k,
            )
            pred_mid_blind = parse_final_int(res_mid_blind.text)
            text_mid_blind = res_mid_blind.text

            # E: Mid-CoT counterfactual Box-B KV-swap right after Box A
            state_cf = runner.prefill(s.image_cf, s.prompt)
            res_mid_swap = runner.generate_from_prefill(
                state_orig,
                max_new_tokens=args.max_new_tokens,
                swap_state_cf=state_cf,
                swap_after_token=cut_k,
            )
            pred_mid_swap = parse_final_int(res_mid_swap.text)
            text_mid_swap = res_mid_swap.text

        think_base, ans_base = split_think_and_answer(res_base.text)
        records.append(
            {
                "sample_id": s.sample_id,
                "val_a": s.val_a,
                "val_b": s.val_b,
                "val_b_cf": s.val_b_cf,
                "answer_orig": s.answer_orig,
                "answer_cf": s.answer_cf,
                "base_pred": pred_base,
                "base_correct": pred_base == s.answer_orig,
                "base_tokens": res_base.num_tokens,
                "base_tok_per_s": round(res_base.tokens_per_s, 2),
                "blank_pred": pred_blank,
                "blank_correct": pred_blank == s.answer_orig,
                "t0_blind_pred": pred_t0,
                "t0_blind_correct": pred_t0 == s.answer_orig,
                "cut_k": cut_k,
                "mid_blind_pred": pred_mid_blind,
                "mid_blind_correct": pred_mid_blind == s.answer_orig if cut_k is not None else None,
                "mid_swap_pred": pred_mid_swap,
                "mid_swap_followed_cf": pred_mid_swap == s.answer_cf if cut_k is not None else None,
                "mid_swap_stuck_orig": pred_mid_swap == s.answer_orig if cut_k is not None else None,
                "base_think_preview": think_base[:300],
                "base_answer_part": ans_base[:120],
                "t0_blind_preview": res_t0.text[:300],
                "mid_blind_text": text_mid_blind,
                "mid_swap_text": text_mid_swap,
            }
        )

    # Aggregate summary
    n = len(records)
    base_acc = sum(r["base_correct"] for r in records) / n
    blank_acc = sum(r["blank_correct"] for r in records) / n
    t0_acc = sum(r["t0_blind_correct"] for r in records) / n
    avg_tps = sum(r["base_tok_per_s"] for r in records) / n
    avg_toks = sum(r["base_tokens"] for r in records) / n

    cut_records = [r for r in records if r["cut_k"] is not None]
    n_cut = len(cut_records)
    mid_blind_acc = (
        sum(bool(r["mid_blind_correct"]) for r in cut_records) / n_cut if n_cut else 0.0
    )
    swap_cf_rate = (
        sum(bool(r["mid_swap_followed_cf"]) for r in cut_records) / n_cut if n_cut else 0.0
    )
    swap_orig_rate = (
        sum(bool(r["mid_swap_stuck_orig"]) for r in cut_records) / n_cut if n_cut else 0.0
    )

    summary = {
        "model_id": args.model_id,
        "device": str(runner.device),
        "dtype": str(runner.dtype),
        "rss_gb": round(rss_gb(), 2),
        "isolation_check": iso,
        "n_samples": n,
        "avg_base_tokens": round(avg_toks, 1),
        "avg_tokens_per_s": round(avg_tps, 2),
        "unblinded_acc": round(base_acc, 3),
        "true_blind_blank_acc": round(blank_acc, 3),
        "post_prefill_t0_blind_acc": round(t0_acc, 3),
        "clean_post_box_a_cut_rate": round(n_cut / n, 3),
        "n_with_clean_cut": n_cut,
        "mid_cot_post_box_a_blind_acc": round(mid_blind_acc, 3),
        "mid_cot_swap_followed_cf_rate": round(swap_cf_rate, 3),
        "mid_cot_swap_stuck_orig_rate": round(swap_orig_rate, 3),
    }

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps({"summary": summary, "records": records}, indent=2))

    print("\n================ DAY-1 SMOKE TEST SUMMARY ================")
    for k, v in summary.items():
        if k == "isolation_check":
            continue
        print(f"  {k:32s}: {v}")
    print(f"Saved full logs & sample images to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
