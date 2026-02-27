from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple, Dict
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


# ----------------------------
# 1) Inputs: 20 AA + sequences
# ----------------------------
AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA20)

SEQS: List[str] = [
    "AAAAAAARRRR",
    "GGGGGGGRRRRR",
    "RRRRRRRRRRRRRRRRRRRRR",
    "KKKKKKKRRRRRR",
    "WWWWWWWRRRRR",

]

MODEL_NAME = "facebook/esm2_t30_150M_UR50D"

# Choose which "model-view" to report:
#   - "gradxinput": Gradient×Input attribution on embeddings (CLS-driven)
#   - "rollout": attention rollout CLS->token
#   - "last_layer": last-layer attention CLS->token
METHODS_TO_RUN = ["rollout"]  # e.g., ["rollout", "gradxinput"]

# Keep each sequence equally weighted (recommended)
SEQ_NORMALIZE = True

# Grad attribution settings (only used when method="gradxinput")
GRAD_ATTR_ABS = True            # use absolute magnitude for stable "share"
GRAD_TARGET = "cls_l2"          # scalar = ||CLS||2


# ----------------------------
# 2) Preprocessing
# ----------------------------
def clean_sequence(seq: str) -> str:
    s = seq.strip().upper()
    s = re.sub(r"[^A-Z]", "", s)
    s = "".join([ch for ch in s if ch in AA_SET])
    return s


def validate_sequences(seqs: List[str]) -> List[str]:
    out: List[str] = []
    for i, s in enumerate(seqs, start=1):
        cs = clean_sequence(s)
        if len(cs) == 0:
            raise ValueError(f"Sequence #{i} becomes empty after cleaning.")
        out.append(cs)
    return out


# ----------------------------
# 3) Attention rollout (CLS->token)
# ----------------------------
def attention_rollout(attentions: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    """
    attentions: tuple of length n_layers, each [batch, heads, L, L]
    returns: [L, L] rollout matrix
    """
    mats = []
    for layer_att in attentions:
        att = layer_att[0].mean(dim=0)  # [L, L] head-mean
        L = att.size(0)
        I = torch.eye(L, device=att.device)
        att = att + I
        att = att / att.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mats.append(att)

    roll = mats[0]
    for i in range(1, len(mats)):
        roll = mats[i] @ roll
    return roll


# ----------------------------
# 4) Data structure
# ----------------------------
@dataclass
class SeqAttn:
    aa_tokens: List[str]
    weights: np.ndarray  # aligned to aa_tokens


def _normalize_seq_weights(w: np.ndarray) -> np.ndarray:
    if SEQ_NORMALIZE:
        w = w / (w.sum() + 1e-12)
    return w


# ----------------------------
# 5) Gradient attribution: Grad×Input on embeddings
# ----------------------------
def _cls_scalar(last_hidden_state: torch.Tensor, target: str = "cls_l2") -> torch.Tensor:
    """
    last_hidden_state: [1, L, H]
    returns scalar for backprop
    """
    cls_vec = last_hidden_state[:, 0, :]  # [1, H]
    if target == "cls_l2":
        return torch.norm(cls_vec, p=2)
    raise ValueError(f"Unknown GRAD_TARGET: {target}")


def _get_gradxinput_token_scores(
    model,
    inputs: Dict[str, torch.Tensor],
    target: str = "cls_l2",
    abs_value: bool = True,
) -> np.ndarray:
    """
    Returns per-token attribution scores (normalized to sum=1), shape [L]
    """
    model.zero_grad(set_to_none=True)

    input_ids = inputs["input_ids"]  # [1, L]
    attention_mask = inputs.get("attention_mask", None)

    emb_layer = model.get_input_embeddings()
    embeds = emb_layer(input_ids)  # [1, L, H]
    embeds = embeds.detach().requires_grad_(True)

    outputs = model(inputs_embeds=embeds, attention_mask=attention_mask, output_attentions=False)
    scalar = _cls_scalar(outputs.last_hidden_state, target=target)
    scalar.backward()

    grads = embeds.grad  # [1, L, H]
    token_attr = (grads * embeds).sum(dim=-1).squeeze(0)  # [L]

    if abs_value:
        token_attr = token_attr.abs()

    token_attr = token_attr / token_attr.sum().clamp_min(1e-12)
    return token_attr.detach().cpu().numpy()


# ----------------------------
# 6) Main per-sequence extraction (attention or gradient)
# ----------------------------
def get_cls_to_token_weights_per_sequence(
    seqs: List[str],
    model_name: str,
    method: str = "gradxinput",
    device: str | None = None,
) -> List[SeqAttn]:
    assert method in {"rollout", "last_layer", "gradxinput"}

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)

    need_attn = method in {"rollout", "last_layer"}
    model = AutoModel.from_pretrained(model_name, output_attentions=need_attn).to(device).eval()

    results: List[SeqAttn] = []
    for s in seqs:
        inputs = tokenizer(s, return_tensors="pt", add_special_tokens=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        token_ids = inputs["input_ids"][0].tolist()
        tokens = tokenizer.convert_ids_to_tokens(token_ids)

        # Token-level scores (length L, includes special tokens)
        if method == "gradxinput":
            cls_to_tok = _get_gradxinput_token_scores(
                model=model,
                inputs=inputs,
                target=GRAD_TARGET,
                abs_value=GRAD_ATTR_ABS,
            )
        else:
            with torch.no_grad():
                outputs = model(**inputs)
            if method == "last_layer":
                att = outputs.attentions[-1][0].mean(dim=0)  # [L, L]
                cls_to_tok = att[0].detach().cpu().numpy()
            else:
                roll = attention_rollout(outputs.attentions)
                cls_to_tok = roll[0].detach().cpu().numpy()

        # Keep only AA tokens and align weights
        aa_tokens: List[str] = []
        aa_weights: List[float] = []
        for tok, w in zip(tokens, cls_to_tok.tolist()):
            if tok in AA_SET:
                aa_tokens.append(tok)
                aa_weights.append(float(w))

        w = np.array(aa_weights, dtype=float)
        w = _normalize_seq_weights(w)
        results.append(SeqAttn(aa_tokens=aa_tokens, weights=w))

    return results


# ----------------------------
# 7) Aggregate to AA-level "model-weighted share"
# ----------------------------
def total_attention_share(seq_attn: List[SeqAttn]) -> pd.DataFrame:
    """
    Output: each AA's total share in the chosen model-view.
    If SEQ_NORMALIZE=True, each sequence contributes equally.
    """
    aa_sum = defaultdict(float)
    total = 0.0

    for item in seq_attn:
        for tok, w in zip(item.aa_tokens, item.weights.tolist()):
            aa_sum[tok] += float(w)
            total += float(w)

    rows = []
    for a in AA20:
        share = aa_sum[a] / (total + 1e-12)
        rows.append({"AA": a, "TotalAttentionShare": share})

    df = pd.DataFrame(rows).sort_values("TotalAttentionShare", ascending=False).reset_index(drop=True)
    return df


def report_top_r(df: pd.DataFrame) -> None:
    r_rank = int(df.index[df["AA"] == "R"][0]) + 1
    r_share = float(df.loc[df["AA"] == "R", "TotalAttentionShare"].iloc[0])
    top_aa = str(df.iloc[0]["AA"])
    top_share = float(df.iloc[0]["TotalAttentionShare"])
    print("\nKey check:")
    print(f"Top AA by TOTAL share: {top_aa} (share={top_share:.6f})")
    print(f"R rank = {r_rank}, R share = {r_share:.6f}")


# ----------------------------
# 8) Run
# ----------------------------
if __name__ == "__main__":
    seqs = validate_sequences(SEQS)
    print(f"Sequences: {len(seqs)}")
    print(f"Model: {MODEL_NAME}")
    print(f"Sequence normalization (equal weight per sequence): {SEQ_NORMALIZE}")

    for method in METHODS_TO_RUN:
        print("\n" + "=" * 72)
        print(f"Attribution/View: {method}")
        if method == "gradxinput":
            print(f"Grad target: {GRAD_TARGET}, abs={GRAD_ATTR_ABS}")

        seq_attn = get_cls_to_token_weights_per_sequence(
            seqs=seqs,
            model_name=MODEL_NAME,
            method=method,
        )
        df = total_attention_share(seq_attn)
        print(df.to_string(index=False))
        report_top_r(df)
