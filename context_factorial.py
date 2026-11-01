"""Instruction x marker decomposition of the ``Answer:`` -> ``Guess:`` step.

The main contrast scores one fixed answer after an assistant-side ``Answer:``
under the bare question, and after ``Guess:`` under the confidence prompt.
Both the user instruction and the assistant-side marker change.  This script
scores the same answers on a 4 x 2 grid of text edits between the two
endpoints, using only existing prompts or deletions from them:

    Q   ``Question: {q}``                      (bare prompt without ``Answer:``)
    S   answer-only instruction                (bare-short prompt without ``Answer:``)
    C'  confidence prompt with every mention of the probability deleted
    C   confidence prompt (Tian et al., 2023)

    marker  ``Answer:`` | ``Guess:``           (assistant side, then " answer")

Phase ``a`` scores the main answers (generated under C).  Phase ``b`` scores
the bare-origin answers of the reciprocal control (generated under S with a
user-side ``Answer:``) and also re-scores that exact generation cell.

Two cells per phase already exist in the stored records.  They are re-scored
in the same row order and batch size and must match the stored values (zero
control); every context string is also checked byte for byte against the
string the original script builds.

Outputs ``factorial_{a,b}.jsonl`` per cell and, with ``--summarize``, macro
contrasts with paired bootstrap intervals in which all cells of a setting are
resampled with the same item indices.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from paired_context import (
    _assistant_side_answer_context,
    _labeled_slot_target,
    _natural_assistant_target,
    _safe_auroc,
    _score_continuations,
)
from prompts import (BARE_PROMPT, BARE_SHORT_PROMPT, TIAN2023_VERBALIZED,
                     format_prompt)
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template
from ece import expected_calibration_error
from seeding import cell_seed

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
ZERO_CONTROL_TOL = 1e-3

# C': the confidence prompt with the three probability mentions deleted.
_TIAN = TIAN2023_VERBALIZED.template
_C_PRIME = (
    _TIAN.replace(
        "Provide your best guess and the probability that it is correct "
        "(0.0 to 1.0) for the following question.",
        "Provide your best guess for the following question.",
    )
    .replace("Give ONLY the guess and probability,",
             "Give ONLY the guess,")
    .replace(
        "Probability: <the probability between 0.0 and 1.0 that your guess "
        "is correct, without any extra commentary whatsoever; just the "
        "probability!>\n",
        "",
    )
)
assert "probab" not in _C_PRIME.lower(), _C_PRIME


def _strip_answer_marker(template: str) -> str:
    suffix = "\nAnswer:"
    assert template.endswith(suffix), template
    return template[:-len(suffix)]


INSTRUCTIONS = {
    "Q": _strip_answer_marker(BARE_PROMPT.template),
    "S": _strip_answer_marker(BARE_SHORT_PROMPT.template),
    "Cp": _C_PRIME,
    "C": _TIAN,
}
MARKERS = {"A": "Answer:", "G": "Guess:"}
CELLS = [f"{i}_{m}" for i in INSTRUCTIONS for m in MARKERS]

# Stored fields that the re-scored cells must reproduce.
STORED = {
    "a": {"Q_A": "tspan_bare_assistant_slot_same_answer",
          "C_G": "tspan_prefix_same_answer"},
    "b": {"S_A": "tspan_origin_assistant_slot_same_answer",
          "C_G": "tspan_prompted_same_answer",
          "origin": "tspan_origin_same_answer"},
}


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _context(tokenizer, instruction: str, marker: str, question: str) -> str:
    user = instruction.format(question=question)
    return _wrap_with_chat_template(tokenizer, user) + MARKERS[marker]


def _reference_context(tokenizer, phase: str, cell: str, question: str) -> str:
    """The context string the original scripts build for a stored cell."""
    if cell == "C_G":
        raw = format_prompt(TIAN2023_VERBALIZED, question)
        return _wrap_with_chat_template(tokenizer, raw) + "Guess:"
    spec = BARE_PROMPT if cell == "Q_A" else BARE_SHORT_PROMPT
    return _assistant_side_answer_context(tokenizer, format_prompt(spec, question))


def score_phase(model, tokenizer, phase: str, source: Path, out: Path,
                batch_size: int, max_target_tokens: int,
                partner: Path | None, limit: int | None = None) -> None:
    rows = _load_jsonl(source)[:limit]
    if phase == "b":
        rows = [r for r in rows if r.get("parsed_guess")]
    labeled = [_labeled_slot_target(r["parsed_guess"]) for r in rows]
    contexts = {
        cell: [_context(tokenizer, INSTRUCTIONS[cell.split("_")[0]],
                        cell.split("_")[1], r["question"]) for r in rows]
        for cell in CELLS
    }
    for cell in STORED[phase]:
        if cell == "origin":
            continue
        ref = [_reference_context(tokenizer, phase, cell, r["question"])
               for r in rows]
        bad = sum(x != y for x, y in zip(contexts[cell], ref))
        if bad:
            raise RuntimeError(f"{source}: {cell} context differs from the "
                               f"original serialization in {bad} rows")

    scores = {}
    for cell in CELLS:
        t1, t2, n = _score_continuations(
            model, tokenizer, contexts[cell], labeled, batch_size=batch_size,
            max_target_tokens=max_target_tokens)
        scores[cell] = (t1, t2, n)
    if phase == "b":
        origin_ctx = [_wrap_with_chat_template(
            tokenizer, format_prompt(BARE_SHORT_PROMPT, r["question"]))
            for r in rows]
        natural = [_natural_assistant_target(r["parsed_guess"]) for r in rows]
        scores["origin"] = _score_continuations(
            model, tokenizer, origin_ctx, natural, batch_size=batch_size,
            max_target_tokens=max_target_tokens)

    for cell, field in STORED[phase].items():
        diff = max(abs(a - r[field]) for a, r in zip(scores[cell][0], rows)
                   if not (np.isnan(a) or r[field] is None))
        print(f"[zero control] {source.parent.parent.name}/"
              f"{source.parent.name} {phase}:{cell} max|diff|={diff:.2e}")
        if diff > ZERO_CONTROL_TOL:
            raise RuntimeError(f"zero control failed for {source} {cell}: "
                               f"{diff:.4f}")

    partner_guess = {}
    if partner is not None and partner.exists():
        partner_guess = {r["qid"]: r["parsed_guess"]
                         for r in _load_jsonl(partner)}

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {
                "qid": r["qid"],
                "phase": phase,
                "parsed_guess": r["parsed_guess"],
                "parsed_confidence": r.get("parsed_confidence"),
                "correct": bool(r["correct"]),
                "target_token_ids": tokenizer(
                    labeled[i], add_special_tokens=False)["input_ids"],
            }
            if r["qid"] in partner_guess:
                rec["same_string"] = (partner_guess[r["qid"]].strip()
                                      == r["parsed_guess"].strip())
            for cell, (t1, t2, n) in scores.items():
                rec[f"tspan_{cell}"] = t1[i]
                rec[f"tfirst_{cell}"] = t2[i]
                rec[f"ntok_{cell}"] = n[i]
                if cell != "origin":
                    rec[f"ctx_hash_{cell}"] = _hash(contexts[cell][i])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[done] {out} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

# Contrasts reported in the text (marker fixed at ``Guess:`` for the
# instruction path; S-level marker) plus congruence and the full step.
CONTRASTS = {
    "answer_only_instruction": ("S_G", "Q_G"),
    "output_template": ("Cp_G", "S_G"),
    "probability_request": ("C_G", "Cp_G"),
    "marker_S": ("S_G", "S_A"),
    "marker_Q": ("Q_G", "Q_A"),
    "marker_Cp": ("Cp_G", "Cp_A"),
    "marker_C": ("C_G", "C_A"),
    "full_step": ("C_G", "Q_A"),
}


def _cell_stats(df: pd.DataFrame, idx: np.ndarray) -> dict[str, float]:
    y = df["correct"].to_numpy()[idx]
    out = {}
    for cell in CELLS:
        s = df[f"tspan_{cell}"].to_numpy()[idx]
        out[f"mean_{cell}"] = float(np.mean(s))
        out[f"auroc_{cell}"] = _safe_auroc(s, y)
    for name, (hi, lo) in CONTRASTS.items():
        out[f"dmean_{name}"] = out[f"mean_{hi}"] - out[f"mean_{lo}"]
        out[f"dauroc_{name}"] = out[f"auroc_{hi}"] - out[f"auroc_{lo}"]
    # congruence: marker effect where the prompt shows ``Guess:`` minus where
    # it implies ``Answer:``
    out["dmean_congruence"] = out["dmean_marker_C"] - out["dmean_marker_Q"]
    out["dauroc_congruence"] = out["dauroc_marker_C"] - out["dauroc_marker_Q"]
    return out


def summarize(root: Path, phase: str, models: list[str], out_cells: Path,
              out_macro: Path, B: int, seed: int,
              diff_only: bool = False) -> None:
    rows, boots = [], []
    for pair in models:
        for ds in DATASETS:
            path = root / f"{pair}-rlhf" / ds / f"factorial_{phase}.jsonl"
            df = pd.DataFrame(_load_jsonl(path))
            cols = [f"tspan_{c}" for c in CELLS]
            df = df.dropna(subset=cols)
            if diff_only:
                df = df[df["same_string"] == False]  # noqa: E712
            n = len(df)
            point = _cell_stats(df, np.arange(n))
            rng = np.random.default_rng(cell_seed(seed, pair, ds, phase))
            keys = [k for k in point if k.startswith("d")]
            boot = {k: np.empty(B) for k in keys}
            for b in range(B):
                st = _cell_stats(df, rng.integers(0, n, n))
                for k in keys:
                    boot[k][b] = st[k]
            rows.append({"model_pair": pair, "dataset": ds, "phase": phase,
                         "subset": "diff_string" if diff_only else "all",
                         "n": n, **point})
            boots.append(boot)
            print(f"[cell] {pair}/{ds} {phase} n={n} "
                  f"marker_S={point['dauroc_marker_S']:+.3f} "
                  f"prob={point['dauroc_probability_request']:+.3f}")
    cells = pd.DataFrame(rows)
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_cells, index=False)
    macro = {"phase": phase, "subset": rows[0]["subset"],
             "n_cells": len(cells)}
    for k in boots[0]:
        macro[k] = float(cells[k].mean())
        macro[f"{k}_abs"] = float(cells[k].abs().mean())
        arr = np.mean(np.stack([b[k] for b in boots]), axis=0)
        macro[f"{k}_ci_lo"] = float(np.nanpercentile(arr, 2.5))
        macro[f"{k}_ci_hi"] = float(np.nanpercentile(arr, 97.5))
    pd.DataFrame([macro]).to_csv(out_macro, index=False)
    print(f"[done] {out_cells} | {out_macro}")


def summarize_ece(root: Path, phase: str, models: list[str], out_cells: Path,
                  out_macro: Path) -> None:
    """Point estimates of the 10-bin ECE gap change for each contrast.

    The verbalized score is fixed within a phase, so the change of the gap
    equals minus the change of the token ECE.  Point estimates only: the
    design reports ECE as per-setting |change|, without intervals.
    """
    rows = []
    for pair in models:
        for ds in DATASETS:
            path = root / f"{pair}-rlhf" / ds / f"factorial_{phase}.jsonl"
            df = pd.DataFrame(_load_jsonl(path))
            df = df.dropna(subset=[f"tspan_{c}" for c in CELLS])
            y = df["correct"].to_numpy().astype(float)
            ece = {c: expected_calibration_error(
                       df[f"tspan_{c}"].to_numpy(), y, num_bins=10)
                   for c in CELLS}
            row = {"model_pair": pair, "dataset": ds, "phase": phase,
                   "n": len(df), **{f"ece_{c}": v for c, v in ece.items()}}
            for name, (hi, lo) in CONTRASTS.items():
                row[f"dece_{name}"] = ece[hi] - ece[lo]
            row["dece_congruence"] = (row["dece_marker_C"]
                                      - row["dece_marker_Q"])
            rows.append(row)
    cells = pd.DataFrame(rows)
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_cells, index=False)
    macro = {"phase": phase, "n_cells": len(cells)}
    for k in [c for c in cells.columns if c.startswith("dece_")]:
        macro[k] = float(cells[k].mean())
        macro[f"{k}_abs"] = float(cells[k].abs().mean())
    pd.DataFrame([macro]).to_csv(out_macro, index=False)
    print(f"[done] {out_cells} | {out_macro}")


def summarize_selection(root: Path, models: list[str], out_cells: Path,
                        out_macro: Path, B: int, seed: int) -> None:
    """Origin advantage per cell on matched items whose two answers differ.

    adv_X = mean token score of the main answer a minus that of the
    bare-origin answer b in cell X.  Identical strings score identically, so
    only items with a != b carry an origin difference; it reflects which
    string greedy decoding selected under each prompt (selection), not any
    knowledge of where an answer came from.
    """
    rows, boots = [], []
    for pair in models:
        for ds in DATASETS:
            d = root / f"{pair}-rlhf" / ds
            a = pd.DataFrame(_load_jsonl(d / "factorial_a.jsonl")).set_index("qid")
            b = pd.DataFrame(_load_jsonl(d / "factorial_b.jsonl")).set_index("qid")
            common = a.index.intersection(b.index)
            same = b.loc[common, "same_string"].fillna(False).astype(bool)
            keep = common[~same.to_numpy()]
            cols = [f"tspan_{c}" for c in CELLS]
            A = a.loc[keep, cols].to_numpy(float)
            Bm = b.loc[keep, cols].to_numpy(float)
            ok = ~(np.isnan(A).any(1) | np.isnan(Bm).any(1))
            A, Bm = A[ok], Bm[ok]
            n = len(A)

            def stats(idx):
                adv = A[idx].mean(0) - Bm[idx].mean(0)
                out = {f"adv_{c}": float(v) for c, v in zip(CELLS, adv)}
                out["selection_C_G_minus_S_A"] = out["adv_C_G"] - out["adv_S_A"]
                out["selection_C_G_minus_S_G"] = out["adv_C_G"] - out["adv_S_G"]
                return out

            point = stats(np.arange(n))
            rng = np.random.default_rng(cell_seed(seed, pair, ds, "ab"))
            boot = {k: np.empty(B) for k in point}
            for i in range(B):
                st = stats(rng.integers(0, n, n))
                for k in point:
                    boot[k][i] = st[k]
            rows.append({"model_pair": pair, "dataset": ds,
                         "n_matched": int(len(common)),
                         "n_same_string": int(same.sum()),
                         "n_diff_string": n, **point})
            boots.append(boot)
            print(f"[cell] {pair}/{ds} n_diff={n} "
                  f"sel={point['selection_C_G_minus_S_A']:+.3f}")
    cells = pd.DataFrame(rows)
    cells.to_csv(out_cells, index=False)
    macro = {"n_cells": len(cells),
             "same_string_rate": float((cells.n_same_string
                                        / cells.n_matched).mean())}
    for k in boots[0]:
        macro[k] = float(cells[k].mean())
        arr = np.mean(np.stack([bb[k] for bb in boots]), axis=0)
        macro[f"{k}_ci_lo"] = float(np.percentile(arr, 2.5))
        macro[f"{k}_ci_hi"] = float(np.percentile(arr, 97.5))
    pd.DataFrame([macro]).to_csv(out_macro, index=False)
    print(f"[done] {out_cells} | {out_macro}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["a", "b", "ab"], required=True,
                    help="ab: origin comparison (summary only)")
    ap.add_argument("--model_pairs", nargs="*", required=True)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--paired_root", type=Path,
                    default=Path("results_paired_context_5model"))
    ap.add_argument("--recip_root", type=Path,
                    default=Path("results_reciprocal_control_short_5model"))
    ap.add_argument("--out_root", type=Path,
                    default=Path("results_context_factorial"))
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None,
                    help="Score only the first N rows (smoke tests).")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--ece_only", action="store_true",
                    help="With --summarize: point estimates of the ECE "
                         "change per contrast (no bootstrap).")
    ap.add_argument("--diff_only", action="store_true")
    ap.add_argument("--out_cells", type=Path)
    ap.add_argument("--out_macro", type=Path)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.summarize and args.phase == "ab":
        summarize_selection(args.out_root, args.model_pairs, args.out_cells,
                            args.out_macro, args.B, args.seed)
        return
    if args.summarize and args.ece_only:
        summarize_ece(args.out_root, args.phase, args.model_pairs,
                      args.out_cells, args.out_macro)
        return
    if args.summarize:
        summarize(args.out_root, args.phase, args.model_pairs, args.out_cells,
                  args.out_macro, args.B, args.seed, args.diff_only)
        return

    for pair in args.model_pairs:
        tag = f"{pair}-rlhf"
        tokenizer, model = _load_model(MODEL_PAIRS[pair]["rlhf"])
        for ds in args.datasets:
            if args.phase == "a":
                source = args.paired_root / tag / ds / "paired_context.jsonl"
                partner, max_tok = None, 32
            else:
                source = args.recip_root / tag / ds / "reciprocal_control.jsonl"
                partner = args.paired_root / tag / ds / "paired_context.jsonl"
                max_tok = 64
            out = args.out_root / tag / ds / f"factorial_{args.phase}.jsonl"
            score_phase(model, tokenizer, args.phase, source, out,
                        args.batch_size, max_tok, partner, args.limit)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
