"""Token probability extraction -- answer readouts plus entropy diagnostic.

Paper-facing token-probability readouts:
- T1: geometric mean probability over the target answer span.
- T2: probability of the first target answer token.

Auxiliary schema field:
- t3_first_step_neg_entropy: negative entropy of the first-step distribution.
  This is retained for diagnostic/backward compatibility, but it is not a
  token-probability confidence readout in the main paper.

The same function is used under bare and verbalized-prefix conditioning contexts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer


@dataclass
class TokenProbResult:
    t1_answer_substring_prob: Optional[float]
    t2_first_token_prob: Optional[float]
    t3_first_step_neg_entropy: Optional[float]
    answer_token_count: int
    raw_decoded: str


@torch.no_grad()
def compute_token_probs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    target_answer: str,
    device: str = "cuda",
    max_target_tokens: int = 32,
) -> TokenProbResult:
    """Compute T1, T2, and the auxiliary first-step entropy diagnostic.

    T1: forward pass on prompt + target_answer; average the token-level
        log probabilities over the target answer span, then exponentiate.
    T2: probability of the target answer's first token under the prompt.
    t3_first_step_neg_entropy: negative entropy of the same first-step
        distribution; retained in the JSONL schema as a diagnostic.
    """
    # Prompt + target tokenization
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    target_ids_full = tokenizer(target_answer, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    if target_ids_full.shape[1] == 0:
        return TokenProbResult(None, None, None, 0, "")

    target_ids = target_ids_full[:, :max_target_tokens]

    full_ids = torch.cat([prompt_ids, target_ids], dim=1)

    outputs = model(full_ids)
    logits = outputs.logits  # [1, seq_len, vocab]

    # Positions: predicting token at index i uses logits at index i-1.
    # Target span occupies positions [prompt_len, prompt_len + target_len).
    prompt_len = prompt_ids.shape[1]
    target_len = target_ids.shape[1]

    # Positions that predict the target span: [prompt_len - 1, ..., prompt_len + target_len - 2].
    # Slice once, apply fp32 log_softmax, then gather. This avoids a Python loop.
    target_logits = logits[0, prompt_len - 1 : prompt_len - 1 + target_len, :]
    target_log_probs = F.log_softmax(target_logits.float(), dim=-1)  # [target_len, vocab]

    # -------- T2: first generation step prob of target's first token --------
    first_step_log_probs = target_log_probs[0]
    first_target_token = target_ids[0, 0].item()
    t2 = float(torch.exp(first_step_log_probs[first_target_token]))

    # -------- Auxiliary diagnostic: negative entropy of first step distribution --------
    first_step_probs = torch.exp(first_step_log_probs)
    entropy = -torch.sum(first_step_probs * first_step_log_probs)
    t3 = float(-entropy)  # negative entropy; sharper = larger value

    # -------- T1: avg log-prob over target span, then exp() --------
    target_log_probs_at_tokens = target_log_probs.gather(
        dim=-1, index=target_ids[0].unsqueeze(-1)
    ).squeeze(-1)  # [target_len]
    avg_log_prob = target_log_probs_at_tokens.mean()
    t1 = float(torch.exp(avg_log_prob))

    decoded = tokenizer.decode(target_ids[0], skip_special_tokens=True)

    return TokenProbResult(
        t1_answer_substring_prob=t1,
        t2_first_token_prob=t2,
        t3_first_step_neg_entropy=t3,
        answer_token_count=target_len,
        raw_decoded=decoded,
    )
