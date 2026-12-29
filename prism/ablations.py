"""Stage 3 cross-phase fusion ablations: adaptive subset search and L2 logistic stacking."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from prism.fusion import RULES, dedupe, fuse_heldout, rank_configs, rules_for
from prism.stage2 import decode_stream


def _rank_scale(train_col: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Empirical-CDF rank scaling fitted strictly on `train_col`."""
    sorted_tr = np.sort(np.asarray(train_col, dtype=float))
    return np.searchsorted(sorted_tr, np.asarray(values, dtype=float), side="right") / float(
        len(sorted_tr)
    )


def logistic_stack_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ho: np.ndarray,
    c: float = 1.0,
    inner: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit an L2 logistic stacker (default C=1.0) on training-column rank-scaled phase scores."""
    X_tr = np.asarray(X_tr, dtype=float)
    y_tr = np.asarray(y_tr, dtype=int)
    X_ho = np.asarray(X_ho, dtype=float)

    def _fit_pred(tr_x: np.ndarray, tr_y: np.ndarray, te_x: np.ndarray) -> np.ndarray:
        z_tr = np.column_stack([_rank_scale(col, col) for col in tr_x.T])
        z_te = np.column_stack([_rank_scale(col, hcol) for col, hcol in zip(tr_x.T, te_x.T)])
        lr = LogisticRegression(C=c, max_iter=1000)
        lr.fit(z_tr, tr_y)
        return lr.predict_proba(z_te)[:, 1].astype(float)

    ho_scores = _fit_pred(X_tr, y_tr, X_ho)
    if not inner:
        return ho_scores, None

    n = len(y_tr)
    idx = np.arange(n)
    oof = np.array(
        [_fit_pred(X_tr[idx != i], y_tr[idx != i], X_tr[i : i + 1])[0] for i in range(n)],
        dtype=float,
    )
    return ho_scores, oof


def adaptive_cross_phase_search(
    caches: dict[str, dict],
    tables: dict[str, pd.DataFrame],
    top_k: int = 3,
) -> tuple[dict, pd.DataFrame]:
    """Adaptive cross-phase search over top-k Stage 2 vectors per phase (S1-S4 x 9 combiners)."""
    phases = list(caches.keys())
    ref = caches[phases[0]]
    y_tr = np.asarray(ref["y"], dtype=int)
    y_ho = np.asarray(ref["y_heldout"], dtype=int)
    subj_tr = np.asarray(ref["subjects"], dtype=str)
    subj_ho = np.asarray(ref["heldout_subjects"], dtype=str)

    meta: list[dict] = []
    loso_vecs: list[np.ndarray] = []
    held_vecs: list[np.ndarray] = []
    for phase in phases:
        cache = caches[phase]
        if list(cache["subjects"]) != list(subj_tr) or not np.array_equal(cache["y"], y_tr):
            raise ValueError("Caches differ in training subjects or labels across phases.")
        if list(cache["heldout_subjects"]) != list(subj_ho) or not np.array_equal(
            cache["y_heldout"], y_ho
        ):
            raise ValueError("Caches differ in held-out subjects or labels across phases.")
        for rank, row in enumerate(tables[phase].head(top_k).itertuples(), start=1):
            keys = [decode_stream(tok) for tok in str(row.Streams).split("|")]
            rule_name = str(row.Fusion)
            L = np.stack([np.asarray(cache["preds"][k], dtype=float) for k in keys], axis=0)
            H = np.stack([np.asarray(cache["preds_heldout"][k], dtype=float) for k in keys], axis=0)
            fl = RULES[rule_name](L)
            fh = fuse_heldout(rule_name, H, L)
            meta.append(
                {
                    "phase": phase,
                    "rank": rank,
                    "loso_auroc": float(roc_auc_score(y_tr, fl)),
                }
            )
            loso_vecs.append(fl)
            held_vecs.append(fh)

    P_tr = np.stack(loso_vecs, axis=0)
    P_ho = np.stack(held_vecs, axis=0)
    task_idx = {p: [i for i, m in enumerate(meta) if m["phase"] == p] for p in phases}
    subsets: list[tuple[str, list[int]]] = []
    for k_per in (1, 2, 3):
        subsets.append(
            (f"S{k_per}(top{k_per}/phase)", [i for p in phases for i in task_idx[p][:k_per]])
        )
    by_auc = sorted(range(len(meta)), key=lambda i: (-meta[i]["loso_auroc"], i))
    for k_g in sorted({3, 4, 5, 6, 8, 12, len(meta)}):
        if k_g <= len(meta):
            subsets.append((f"S4(global-top{k_g})", by_auc[:k_g]))

    rows = []
    for sel_label, idx in dedupe(subsets):
        for rule_name, fn in rules_for(len(idx), RULES).items():
            s_tr = fn(P_tr[idx])
            rows.append(
                {
                    "Selection": sel_label,
                    "Fusion": rule_name,
                    "K": len(idx),
                    "AUROC": float(roc_auc_score(y_tr, s_tr)),
                    "idx": idx,
                }
            )
    ranked = rank_configs(pd.DataFrame(rows), "AUROC", "K", "Fusion", "Selection")
    best = ranked.iloc[0]
    best_idx = list(best["idx"])
    best_rule = str(best["Fusion"])
    s_train = RULES[best_rule](P_tr[best_idx])
    s_held = fuse_heldout(best_rule, P_ho[best_idx], P_tr[best_idx])

    summary = {
        "mode": "adaptive_search",
        "selection": str(best["Selection"]),
        "fusion": best_rule,
        "k_streams": int(best["K"]),
        "loso_auroc": float(best["AUROC"]),
        "held_auroc": float(roc_auc_score(y_ho, s_held)),
    }
    df_scores = pd.concat(
        [
            pd.DataFrame(
                {"subject": subj_tr, "y": y_tr, "phase": "adaptive_search", "split": "loso", "score": s_train}
            ),
            pd.DataFrame(
                {"subject": subj_ho, "y": y_ho, "phase": "adaptive_search", "split": "heldout", "score": s_held}
            ),
        ],
        ignore_index=True,
    )
    return summary, df_scores
