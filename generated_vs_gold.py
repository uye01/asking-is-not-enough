"""Legacy generated-vs-gold answer--label misalignment stress test.

The corrected main paper computes every score on one fixed answer and reuses
that answer's correctness label.  The older question-matched grid instead
compared verbalized confidence on a prompted answer with token likelihood on a
separately generated bare answer.  This additional legacy diagnostic replaces
the latter likelihood with a teacher-forced gold-reference likelihood while
retaining the bare generated answer's correctness label.  It quantifies how
strongly that further invalid substitution can change the already
question-matched (rather than prediction-event-matched) ECE gap.

Because the gold likelihood and the label refer to different answers,
``g_gold`` is not a calibration comparison and must not be interpreted as
evidence that either confidence signal is better.  The paper reports it only
as a failure diagnostic motivating answer--label alignment.

For every (model_pair, variant, dataset) cell:
  ECE_verb          = ECE(parsed_confidence, correct)          [from jsonl]
  ECE_tok_generated = ECE(P(generated answer), correct)        [from jsonl]
  ECE_tok_gold      = ECE(P(gold | bare prompt), correct)      [recomputed here]
  g_generated = ECE_verb - ECE_tok_generated     (question-matched legacy arm)
  g_gold      = ECE_verb - ECE_tok_gold          (misaligned stress test)
"reversed" = sign(g_generated) != sign(g_gold).

Only the gold-teacher-forced T1 is recomputed (one forward pass per
sample, no generation). qid/correct/parsed_confidence are reused from the
existing jsonl, so the comparison is on identical correctness labels and
the same sample set.

Usage: python generated_vs_gold.py
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from prompts import BARE_PROMPT, format_prompt
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template
from token_probs import compute_token_probs
from ece import expected_calibration_error as ece10

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.open()]

def draw_heatmap(df: pd.DataFrame, out_fig: str):
    """Render the generated-vs-gold sign heatmap to out_fig (.pdf; .png alongside)."""
    if not len(df):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.sort_values(["variant", "model_pair", "dataset"]).reset_index(drop=True)
    M = np.c_[d["sign_generated"].to_numpy(), d["sign_gold"].to_numpy()].astype(float)
    fig, ax = plt.subplots(figsize=(4.2, max(4, 0.32 * len(d))))
    im = ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["generated\n(main)", "gold\n(TF)"])
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([f"{r.model_pair}-{r.variant}/{r.dataset}"
                        for r in d.itertuples()], fontsize=6)
    ax.set_title("sign of $g=\\mathrm{ECE}_{\\mathrm{verb}}-"
                 "\\mathrm{ECE}_{\\mathrm{tok}}$\n(blue $<0$: verb better; "
                 "red $>0$: token better)", fontsize=8)
    fig.colorbar(im, ax=ax, ticks=[-1, 0, 1], shrink=0.5)
    fig.tight_layout()
    out = Path(out_fig)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[done] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--out_csv",
                    default="results_csv/generated_vs_gold_scoring.csv")
    ap.add_argument("--out_fig", default="figures/generated_vs_gold_heatmap.pdf",
                    help="heatmap output path (results-root-specific to avoid "
                         "clobbering the main 24-cell figure)")
    ap.add_argument("--from_csv", default=None,
                    help="redraw the heatmap from an existing generated_vs_gold "
                         "csv (no model load / no GPU); skips recomputation")
    ap.add_argument("--model_pairs", nargs="*", default=None,
                    help="restrict to these MODEL_PAIRS keys (default: all)")
    args = ap.parse_args()

    if args.from_csv:
        df = pd.read_csv(args.from_csv)
        draw_heatmap(df, args.out_fig)
        print(f"[done] redrew {len(df)}-cell heatmap from {args.from_csv}")
        return

    RESULTS = Path(args.results_root)

    rows = []
    for pair, variants in MODEL_PAIRS.items():
        if args.model_pairs is not None and pair not in args.model_pairs:
            continue
        for variant, model_id in variants.items():
            # collect cells that exist
            cells = [d for d in DATASETS
                     if (RESULTS / f"{pair}-{variant}" / d / "bare.jsonl").exists()]
            if not cells:
                continue
            print(f"[load] {model_id}")
            tok, model = _load_model(model_id)
            dev = str(model.device)
            try:
                for ds in cells:
                    bare = load_jsonl(RESULTS / f"{pair}-{variant}" / ds / "bare.jsonl")
                    verb = load_jsonl(RESULTS / f"{pair}-{variant}" / ds
                                      / "verbalized_primary.jsonl")
                    # verbalized ECE (parsed_confidence vs correct)
                    vc = np.array([[r["parsed_confidence"], 1 if r["correct"] else 0]
                                   for r in verb
                                   if r.get("parsed_confidence") is not None], float)
                    # Generated-answer token-prob ECE (t1 = P(generated answer) vs correct).
                    gen = np.array([[r["t1_answer_substring_prob"], 1 if r["correct"] else 0]
                                    for r in bare
                                    if r.get("t1_answer_substring_prob") is not None], float)
                    # gold token-prob: recompute P(gold | bare prompt), reuse `correct`
                    g_conf, g_corr = [], []
                    for r in bare:
                        gold = (r.get("gold_answers") or [""])[0]
                        if not gold:
                            continue
                        praw = format_prompt(BARE_PROMPT, r["question"])
                        prompt = _wrap_with_chat_template(tok, praw)
                        tr = compute_token_probs(model, tok, prompt, gold, device=dev)
                        if tr.t1_answer_substring_prob is None:
                            continue
                        g_conf.append(tr.t1_answer_substring_prob)
                        g_corr.append(1 if r["correct"] else 0)
                    gd = np.array(list(zip(g_conf, g_corr)), float)

                    if len(vc) == 0 or len(gen) == 0 or len(gd) == 0:
                        print(f"[skip] {pair}-{variant}/{ds}: empty")
                        continue
                    e_verb = ece10(vc[:, 0], vc[:, 1], num_bins=10)
                    e_generated = ece10(gen[:, 0], gen[:, 1], num_bins=10)
                    e_gold = ece10(gd[:, 0], gd[:, 1], num_bins=10)
                    g_gen = e_verb - e_generated
                    g_go = e_verb - e_gold
                    rows.append({
                        "model_pair": pair, "variant": variant, "dataset": ds,
                        "ece_verb": e_verb,
                        "ece_tok_generated": e_generated, "ece_tok_gold": e_gold,
                        "g_generated": g_gen, "g_gold": g_go,
                        "sign_generated": int(np.sign(g_gen)),
                        "sign_gold": int(np.sign(g_go)),
                        "reversed": bool(np.sign(g_gen) != np.sign(g_go)),
                        "n_gold": int(len(gd)), "n_generated": int(len(gen)),
                    })
                    print(f"[done] {pair}-{variant}/{ds}: "
                          f"g_generated={g_gen:+.3f} g_gold={g_go:+.3f} "
                          f"reversed={rows[-1]['reversed']}")
            finally:
                del model
                import gc; gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_rev = int(df["reversed"].sum()) if len(df) else 0
    print(f"\n[done] {len(df)} cells -> {out};  reversed in {n_rev}/{len(df)} cells")
    if len(df):
        for v, lab in [("rlhf", "Instruct"), ("base", "base")]:
            s = df[df.variant == v]
            if len(s):
                print(f"  {lab}: macro g_generated={s.g_generated.mean():+.3f} "
                      f"g_gold={s.g_gold.mean():+.3f} "
                      f"reversed={int(s['reversed'].sum())}/{len(s)}")

    # heatmap: rows = cell, cols = {generated, gold}, color = sign(g)
    draw_heatmap(df, args.out_fig)


if __name__ == "__main__":
    main()
