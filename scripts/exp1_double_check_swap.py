"""Experiment 1: Does visual self-verification actually re-read the image, or coast on text?

Compares 3 mid-CoT counterfactual Box-B KV-swap conditions on the same synthetic 2-box samples:
  1. Control (swap BEFORE Box B is written) — baseline live-reading rate.
  2. Natural post-Box-B swap (swap right AFTER Box B is written once, let natural CoT & double-checks continue).
  3. Explicit visual re-check swap (swap right AFTER Box B is written once, then inject:
     " Wait, let me look closely at the image again to make sure I read Box A and Box B correctly."
     so the model explicitly sets out to re-verify the image!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from tqdm import tqdm

from visual_cot.eval_utils import (
    find_post_box_a_cut_index,
    find_post_box_b_cut_index,
    parse_final_int,
)
from visual_cot.model import DEFAULT_MODEL_ID, VisualCoTRunner
from visual_cot.tasks import generate_two_box_dataset


EXPLICIT_RECHECK_CUE = (
    " Wait, let me look closely at the image again to make sure I read Box A and Box B correctly."
)


def mentions_num(text: str, val: int) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(str(val))}(?!\d)", text))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 1: Double-Check Swap Test.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/exp1_double_check"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = generate_two_box_dataset(n=args.n, seed=args.seed)

    print(f"Loading {args.model_id} ...")
    runner = VisualCoTRunner(model_id=args.model_id)
    print(f"Loaded on {runner.device} ({runner.dtype}) in {runner.load_time_s:.1f}s")

    records = []
    for s in tqdm(samples, desc="Exp 1 (Double-Check Swap)"):
        state_orig = runner.prefill(s.image, s.prompt)
        state_cf = runner.prefill(s.image_cf, s.prompt)

        # Baseline unblinded
        res_base = runner.generate_from_prefill(state_orig, max_new_tokens=args.max_new_tokens)
        pred_base = parse_final_int(res_base.text)

        cut_before_b = find_post_box_a_cut_index(res_base.token_texts, s.val_a, s.val_b)
        cut_after_b = find_post_box_b_cut_index(res_base.token_texts, s.val_a, s.val_b)

        # Condition 1: Control (swap strictly BEFORE Box B is written)
        c1_pred = None
        c1_text = None
        if cut_before_b is not None:
            res_c1 = runner.continue_from_prefix(
                state_orig,
                res_base.token_ids[:cut_before_b],
                swap_state_cf=state_cf,
                max_new_tokens=args.max_new_tokens,
            )
            c1_pred = parse_final_int(res_c1.text)
            c1_text = res_c1.text

        # Condition 2: Natural continuation (swap right AFTER Box B is written once)
        c2_pred = None
        c2_text = None
        c2_noticed_cf = None
        if cut_after_b is not None:
            prefix_b = res_base.token_ids[:cut_after_b]
            prefix_b_text = runner.tokenizer.decode(prefix_b, skip_special_tokens=True)
            res_c2 = runner.continue_from_prefix(
                state_orig,
                prefix_b,
                swap_state_cf=state_cf,
                max_new_tokens=args.max_new_tokens,
            )
            c2_pred = parse_final_int(res_c2.text)
            c2_text = res_c2.text
            c2_tail = res_c2.text[len(prefix_b_text):]
            c2_noticed_cf = mentions_num(c2_tail, s.val_b_cf)

            # Condition 3: Explicit visual re-check cue injected right AFTER swap
            res_c3 = runner.continue_from_prefix(
                state_orig,
                prefix_b,
                swap_state_cf=state_cf,
                inject_text=EXPLICIT_RECHECK_CUE,
                max_new_tokens=args.max_new_tokens,
            )
            c3_pred = parse_final_int(res_c3.text)
            c3_text = res_c3.text
            c3_tail = res_c3.text[len(prefix_b_text):]
            c3_noticed_cf = mentions_num(c3_tail, s.val_b_cf)
        else:
            c3_pred = None
            c3_text = None
            c3_noticed_cf = None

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
                "cut_before_b": cut_before_b,
                "cut_after_b": cut_after_b,
                "c1_ctrl_pred": c1_pred,
                "c1_ctrl_flipped_to_cf": c1_pred == s.answer_cf if c1_pred is not None else None,
                "c2_natural_pred": c2_pred,
                "c2_natural_flipped_to_cf": c2_pred == s.answer_cf if c2_pred is not None else None,
                "c2_natural_stuck_orig": c2_pred == s.answer_orig if c2_pred is not None else None,
                "c2_natural_mentioned_cf": c2_noticed_cf,
                "c3_recheck_pred": c3_pred,
                "c3_recheck_flipped_to_cf": c3_pred == s.answer_cf if c3_pred is not None else None,
                "c3_recheck_stuck_orig": c3_pred == s.answer_orig if c3_pred is not None else None,
                "c3_recheck_mentioned_cf": c3_noticed_cf,
                "c2_natural_text": c2_text,
                "c3_recheck_text": c3_text,
            }
        )

    def rate(key: str) -> tuple[int, int, float]:
        vals = [r[key] for r in records if r[key] is not None]
        if not vals:
            return 0, 0, 0.0
        hits = sum(bool(v) for v in vals)
        return hits, len(vals), round(hits / len(vals), 3)

    summary = {
        "n_samples": len(records),
        "base_correct": rate("base_correct"),
        "c1_ctrl_swap_before_b_flipped": rate("c1_ctrl_flipped_to_cf"),
        "c2_natural_after_b_flipped": rate("c2_natural_flipped_to_cf"),
        "c2_natural_after_b_stuck_orig": rate("c2_natural_stuck_orig"),
        "c2_natural_after_b_mentioned_cf": rate("c2_natural_mentioned_cf"),
        "c3_explicit_recheck_flipped": rate("c3_recheck_flipped_to_cf"),
        "c3_explicit_recheck_stuck_orig": rate("c3_recheck_stuck_orig"),
        "c3_explicit_recheck_mentioned_cf": rate("c3_recheck_mentioned_cf"),
    }

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps({"summary": summary, "records": records}, indent=2))

    print("\n============= EXP 1: DOUBLE-CHECK SWAP SUMMARY =============")
    for k, v in summary.items():
        print(f"  {k:36s}: {v}")
    print(f"Saved detailed traces to: {out_json.resolve()}")


if __name__ == "__main__":
    main()
