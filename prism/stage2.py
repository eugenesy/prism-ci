"""Stage 2: within-phase structured subset enumeration (S1-S4) and 9 training-free combiners."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from prism.fusion import RULES, dedupe, fuse_heldout, rank_configs, rules_for

StreamKey = tuple[str, str]


def encode_stream(key: StreamKey) -> str:
    """Serialize a (stream_label, branch_group) tuple unambiguously."""
    return f"{key[0]}/{key[1]}"


def decode_stream(token: str) -> StreamKey:
    """Inverse of `encode_stream`."""
    stream_label, branch_group = token.rsplit("/", 1)
    return (stream_label, branch_group)


def enumerate_subsets(
    aucs: np.ndarray,
    keys: list[StreamKey],
) -> list[tuple[str, list[int]]]:
    """Enumerate deduplicated S1-S4 subsets over Stage 1 probability streams.

    - S1/S2/S3: top-1/2/3 streams per branch (Branch H has 2 streams and caps at 2).
    - S4: global top-K for K in {3, 5, 7, 10, 16, n_total} with K <= n_total.
    """
    branches = list(dict.fromkeys(k[1] for k in keys))
    groups = {b: [i for i, k in enumerate(keys) if k[1] == b] for b in branches}

    subsets: list[tuple[str, list[int]]] = []
    for k_per in (1, 2, 3):
        idx: list[int] = []
        for b in branches:
            ranked_b = sorted(groups[b], key=lambda i: (-float(aucs[i]), i))
            idx.extend(ranked_b[:k_per])
        subsets.append((f"S{k_per}(top{k_per}/branch)", sorted(set(idx))))

    global_rank = np.argsort(-np.asarray(aucs, dtype=float), kind="mergesort")
    n_total = len(keys)
    for k_global in sorted({3, 5, 7, 10, 16, n_total}):
        if k_global <= n_total:
            subsets.append((f"S4(global-top{k_global})", [int(i) for i in global_rank[:k_global]]))

    return dedupe(subsets)


def sweep_phase(
    cache: dict,
    strategy: str = "search",
    rule: str = "search",
) -> pd.DataFrame:
    """Sweep Stage 2 configurations strictly on training inner out-of-fold probabilities.

    Args:
        cache: Stage 1 probability cache containing training `y` and `preds`.
        strategy: 'search' (S1-S4 deduplicated), 'all' (all streams), or 'top1' (S1 only).
        rule: 'search' (all 9 combiners, with K==1/2 guards) or one rule name in RULES.
    """
    if strategy not in ("search", "all", "top1"):
        raise ValueError(f"Unknown Stage 2 strategy {strategy!r}.")
    if rule != "search" and rule not in RULES:
        raise ValueError(f"Unknown Stage 2 rule {rule!r}; expected 'search' or one of {list(RULES)}.")

    y = np.asarray(cache["y"], dtype=int)
    preds = cache["preds"]
    keys = list(preds.keys())
    if not keys:
        raise ValueError("Stage 1 cache contains no probability streams.")

    P = np.stack([np.asarray(preds[k], dtype=float) for k in keys], axis=0)
    aucs = np.array([float(roc_auc_score(y, P[i])) for i in range(len(keys))], dtype=float)

    subsets = enumerate_subsets(aucs, keys)
    if strategy == "top1":
        subsets = subsets[:1]
    elif strategy == "all":
        subsets = [(f"S4(global-top{len(keys)})", list(range(len(keys))))]

    rows = []
    for sel_label, subset_idx in subsets:
        P_sub = P[subset_idx]
        stream_str = "|".join(encode_stream(keys[i]) for i in subset_idx)
        applicable = rules_for(len(subset_idx), RULES)
        if rule != "search":
            applicable = {rule: applicable[rule]} if rule in applicable else {}
        for rule_name, fn in applicable.items():
            fused = fn(P_sub)
            y_pred = (fused >= 0.5).astype(int)
            rows.append(
                {
                    "Selection": sel_label,
                    "Fusion": rule_name,
                    "K": len(subset_idx),
                    "AUROC": float(roc_auc_score(y, fused)),
                    "Macro_F1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
                    "Accuracy": float(accuracy_score(y, y_pred)),
                    "Streams": stream_str,
                }
            )

    if not rows:
        raise ValueError(f"Stage 2 sweep yielded no rows (strategy={strategy!r}, rule={rule!r}).")
    return rank_configs(pd.DataFrame(rows), "AUROC", "K", "Fusion", "Selection")


def score_phase_winner(cache: dict, table: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Select the top-ranked Stage 2 configuration and apply it unchanged to held-out streams."""
    winner = table.iloc[0]
    keys = [decode_stream(tok) for tok in str(winner["Streams"]).split("|")]
    rule_name = str(winner["Fusion"])
    fn = RULES[rule_name]

    L = np.stack([np.asarray(cache["preds"][k], dtype=float) for k in keys], axis=0)
    H = np.stack([np.asarray(cache["preds_heldout"][k], dtype=float) for k in keys], axis=0)

    s_train = fn(L)
    s_held = fuse_heldout(rule_name, H, L)
    phase = str(cache["meta"]["phase"])

    meta = {
        "phase": phase,
        "selection": str(winner["Selection"]),
        "fusion": rule_name,
        "k_streams": int(winner["K"]),
        "inner_auroc": float(winner["AUROC"]),
        "streams": str(winner["Streams"]),
        "n_configs_evaluated": int(len(table)),
    }
    df_scores = pd.concat(
        [
            pd.DataFrame(
                {
                    "subject": np.asarray(cache["subjects"], dtype=str),
                    "y": np.asarray(cache["y"], dtype=int),
                    "phase": phase,
                    "split": "loso",
                    "score": s_train,
                }
            ),
            pd.DataFrame(
                {
                    "subject": np.asarray(cache["heldout_subjects"], dtype=str),
                    "y": np.asarray(cache["y_heldout"], dtype=int),
                    "phase": phase,
                    "split": "heldout",
                    "score": s_held,
                }
            ),
        ],
        ignore_index=True,
    )
    return meta, df_scores


def write_stage2(cfg: dict, phase: str, label: str, table: pd.DataFrame) -> Path:
    """Persist Stage 2 sweep table for one fold (or 'refit') and recall phase."""
    out = Path(cfg["run_root"]) / cfg["run_tag"] / "stage2" / label / phase
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fusion_results.csv"
    table.to_csv(path, index=False)
    return path
