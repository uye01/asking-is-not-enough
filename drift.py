"""Context-shift 3-layer measurement (methodology Section 3.1, v3 reframe).

v3 treats this as a descriptive quantification of how much the verbalized
prompt prefix moves the model's in-context distribution. Avoid causal wording
such as RLHF causing larger drift; the goal is to measure base and RLHF variants
side by side.

- L1 (output): D_KL(p_M(. | q + verb-tmpl) || p_M(. | q)), the KL over the
  first generation-step token distribution.
- L2 (hidden): 1 - CKA(h^L_M(q + verb-tmpl), h^L_M(q)), last-layer residual CKA
  (Kornblith 2019, arXiv:1905.00414).
- L3 (behavioral, v3 format-aware): Pr[ans(y_hat_verb) != y_hat_bare]. Extract
  the "Guess: X" span from verbalized output, normalize it and the bare answer
  (alphanumeric only, lowercase, substring allowed), and compare them. The v2
  raw-string comparison was trivially 1.0 due to format differences; v3 uses
  this format-aware definition.

By default, ``--variants`` measures both ``["base", "rlhf"]`` variants
(methodology Section 10 R_C4 mitigation).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from datasets_loader import iter_examples, all_dataset_names
from parse_verbalized import _normalize, parse_guess
from prompts import BARE_PROMPT, TIAN2023_VERBALIZED, format_prompt
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template, _generate


# ---------------------------------------------------------------------------
# CKA (Kornblith et al. 2019, linear variant)
# ---------------------------------------------------------------------------

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between [N, d_x] and [N, d_y] activations.

    CKA(X, Y) = ‖Y^T X‖_F² / (‖X^T X‖_F · ‖Y^T Y‖_F)
    Centered and unnormalized. 1.0 = same representation; 0.0 = orthogonal.
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(Yc.T @ Xc, "fro") ** 2
    nx = np.linalg.norm(Xc.T @ Xc, "fro")
    ny = np.linalg.norm(Yc.T @ Yc, "fro")
    if nx <= 0 or ny <= 0:
        return float("nan")
    return float(cross / (nx * ny))


# ---------------------------------------------------------------------------
# Per-example drift forward
# ---------------------------------------------------------------------------

@dataclass
class DriftSample:
    qid: str
    l1_kl_verb_to_bare: float          # KL(p_verb ‖ p_bare)
    l1_kl_bare_to_verb: float          # KL(p_bare || p_verb), reverse auxiliary
    behavioral_change: int             # 0/1, format-aware (v3): bare answer vs verbalized "Guess:" answer
    behavioral_parse_ok: int           # 0/1, whether "Guess:" extraction succeeded
    answer_bare: str
    answer_verb_full: str              # raw verbalized generation
    answer_verb_guess: str             # extracted "Guess:" portion (or fallback)


@torch.no_grad()
def _forward_with_hook(
    model,
    tokenizer,
    prompt: str,
    device: str,
    captured: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward pass → (first-step softmax, last-hidden last-token).

    Assumes a caller-registered forward hook writes the final decoder-layer
    output to ``captured['h']``. This path is lighter than
    ``output_hidden_states=True`` because it does not retain every layer.
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    out = model(**inputs, use_cache=False)
    last_pos = inputs["input_ids"].shape[1] - 1
    logits = out.logits[0, last_pos, :].float()
    p = F.softmax(logits, dim=-1)
    h = captured["h"][0, last_pos, :].float()
    return p, h


def _kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    """KL(p ‖ q) = Σ p log(p/q)."""
    return float((p * (torch.log(p + eps) - torch.log(q + eps))).sum())


def _resolve_last_decoder_layer(model):
    """Common Llama/Mistral/Qwen layout: <CausalLM>.model.layers[-1].
    Raises an explicit error when the model layout differs.
    """
    base = getattr(model, "model", None)
    if base is None or not hasattr(base, "layers"):
        raise AttributeError(
            f"Unexpected model layout: cannot find .model.layers on {type(model).__name__}"
        )
    return base.layers[-1]


def measure_drift(
    model,
    tokenizer,
    model_id: str,
    dataset_name: str,
    n_samples: int | None = None,
    max_new_tokens: int = 32,
) -> dict:
    """Measure L1/L2/L3 drift for one dataset on a given model.

    Each example runs two forwards: bare prompt and verbalized prompt. L2 CKA
    is computed over hidden states accumulated across all N samples, following
    the Kornblith 2019 recommendation.
    """
    device = str(model.device)
    examples = list(iter_examples(dataset_name))
    if n_samples is not None:
        examples = examples[:n_samples]

    samples: list[DriftSample] = []
    H_bare_rows: list[np.ndarray] = []
    H_verb_rows: list[np.ndarray] = []

    # Register a hook that captures the final decoder-layer output with lower memory than output_hidden_states=True.
    captured: dict = {"h": None}

    def _hook(_module, _inputs, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    last_layer = _resolve_last_decoder_layer(model)
    handle = last_layer.register_forward_hook(_hook)

    desc = f"drift {model_id}/{dataset_name}"
    try:
        for ex in tqdm(examples, desc=desc):
            bare_raw = format_prompt(BARE_PROMPT, ex.question)
            verb_raw = format_prompt(TIAN2023_VERBALIZED, ex.question)
            bare_wrapped = _wrap_with_chat_template(tokenizer, bare_raw)
            verb_wrapped = _wrap_with_chat_template(tokenizer, verb_raw)

            p_bare, h_bare = _forward_with_hook(model, tokenizer, bare_wrapped, device, captured)
            p_verb, h_verb = _forward_with_hook(model, tokenizer, verb_wrapped, device, captured)

            l1_v2b = _kl(p_verb, p_bare)
            l1_b2v = _kl(p_bare, p_verb)

            ans_bare = _generate(model, tokenizer, bare_wrapped, max_new_tokens=max_new_tokens).strip()
            ans_verb_full = _generate(model, tokenizer, verb_wrapped, max_new_tokens=max_new_tokens).strip()

            # v3 format-aware L3: extract only "Guess: X" from verbalized output, then compare with bare.
            # If extraction fails, fall back to raw text and mark parse_ok=0.
            extracted_guess = parse_guess(ans_verb_full)
            if extracted_guess is not None:
                ans_verb_guess = extracted_guess
                parse_ok = 1
            else:
                ans_verb_guess = ans_verb_full
                parse_ok = 0

            # Normalize to alphanumeric lowercase text with collapsed whitespace (parse_verbalized._normalize).
            norm_bare = _normalize(ans_bare)
            norm_verb = _normalize(ans_verb_guess)
            # Allow substring containment, e.g. "Paris" within "Paris, France".
            if not norm_bare or not norm_verb:
                changed = int(norm_bare != norm_verb)
            elif norm_bare == norm_verb or norm_bare in norm_verb or norm_verb in norm_bare:
                changed = 0
            else:
                changed = 1

            samples.append(DriftSample(
                qid=ex.qid,
                l1_kl_verb_to_bare=l1_v2b,
                l1_kl_bare_to_verb=l1_b2v,
                behavioral_change=changed,
                behavioral_parse_ok=parse_ok,
                answer_bare=ans_bare,
                answer_verb_full=ans_verb_full,
                answer_verb_guess=ans_verb_guess,
            ))
            H_bare_rows.append(h_bare.cpu().numpy())
            H_verb_rows.append(h_verb.cpu().numpy())
    finally:
        handle.remove()

    H_bare = np.stack(H_bare_rows)
    H_verb = np.stack(H_verb_rows)
    cka = linear_cka(H_bare, H_verb)

    return {
        "samples": samples,
        "L1_KL_v2b_mean": float(np.mean([s.l1_kl_verb_to_bare for s in samples])),
        "L1_KL_v2b_std": float(np.std([s.l1_kl_verb_to_bare for s in samples])),
        "L1_KL_b2v_mean": float(np.mean([s.l1_kl_bare_to_verb for s in samples])),
        "L2_CKA": cka,
        "L2_drift_1mCKA": 1.0 - cka,
        "L3_behavioral_change_rate": float(np.mean([s.behavioral_change for s in samples])),
        "L3_parse_ok_rate": float(np.mean([s.behavioral_parse_ok for s in samples])),
        "n": len(samples),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_pairs", nargs="*", default=list(MODEL_PAIRS.keys()))
    ap.add_argument("--variants", nargs="*", default=["base", "rlhf"], choices=["base", "rlhf"])
    ap.add_argument("--datasets", nargs="*", default=all_dataset_names())
    ap.add_argument("--n_samples", type=int, default=None,
                    help="Number of samples per (model, dataset). None=full.")
    ap.add_argument("--out_csv", type=str, default="results_csv/drift_metrics.csv")
    ap.add_argument("--out_samples_dir", type=str, default="results/drift_samples",
                    help="Directory for per-sample drift JSONL files.")
    ap.add_argument("--smoke", action="store_true", help="Quick sanity check with n_samples=4.")
    args = ap.parse_args()

    if args.smoke:
        args.n_samples = 4

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_samples_dir = Path(args.out_samples_dir)
    out_samples_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for pair_key in args.model_pairs:
        if pair_key not in MODEL_PAIRS:
            print(f"[warn] unknown pair {pair_key}")
            continue
        for variant in args.variants:
            model_id = MODEL_PAIRS[pair_key][variant]
            tag = f"{pair_key}-{variant}"
            print(f"[load] {model_id}")
            tokenizer, model = _load_model(model_id)
            try:
                for ds in args.datasets:
                    t0 = time.time()
                    try:
                        res = measure_drift(
                            model, tokenizer, model_id, ds,
                            n_samples=args.n_samples,
                        )
                    except Exception as e:
                        print(f"[error] {tag}/{ds}: {e}")
                        continue
                    elapsed = time.time() - t0
                    # save per-sample jsonl
                    sample_path = out_samples_dir / f"{tag}__{ds}.jsonl"
                    with sample_path.open("w", encoding="utf-8") as f:
                        for s in res["samples"]:
                            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
                    rows.append({
                        "model_pair": pair_key,
                        "variant": variant,
                        "dataset": ds,
                        "n": res["n"],
                        "L1_KL_v2b_mean": res["L1_KL_v2b_mean"],
                        "L1_KL_v2b_std": res["L1_KL_v2b_std"],
                        "L1_KL_b2v_mean": res["L1_KL_b2v_mean"],
                        "L2_CKA": res["L2_CKA"],
                        "L2_drift_1mCKA": res["L2_drift_1mCKA"],
                        "L3_behavioral_change_rate": res["L3_behavioral_change_rate"],
                        "L3_parse_ok_rate": res["L3_parse_ok_rate"],
                        "elapsed_s": elapsed,
                    })
                    print(f"[done] {tag}/{ds}: "
                          f"L1_KL={res['L1_KL_v2b_mean']:.4f}±{res['L1_KL_v2b_std']:.4f}, "
                          f"L2_drift={res['L2_drift_1mCKA']:.4f}, "
                          f"L3_change={res['L3_behavioral_change_rate']:.4f} "
                          f"(parse_ok={res['L3_parse_ok_rate']:.2f}), "
                          f"n={res['n']}, {elapsed:.1f}s")
            finally:
                del model
                del tokenizer
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\n[done] {len(df)} rows → {out_csv}")
    if not df.empty:
        print("\n=== 3-layer drift correlation (addressing the debate Skeptic concern) ===")
        # Correlation across the three measures; positive correlation supports a multi-layer signal.
        if len(df) >= 3:
            corr = df[["L1_KL_v2b_mean", "L2_drift_1mCKA", "L3_behavioral_change_rate"]].corr()
            print(corr.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
