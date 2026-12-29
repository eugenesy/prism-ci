"""Stage 1 base classifier factories (unweighted, deterministic seed)."""
from __future__ import annotations

import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

ALL_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "knn",
    "svm",
    "random_forest",
    "lightgbm",
    "xgboost",
    "mlp",
)
TREE_MODELS: frozenset[str] = frozenset({"random_forest", "lightgbm", "xgboost"})


def make_model(name: str, branch: str = "A", seed: int = 42):
    """Instantiate an unweighted Stage 1 classifier matching the PRISM-CI specification.

    Logistic regression uses C=1.0 (max_iter=1000) for Branch A and C=0.05 (max_iter=2000)
    for Branches V and H. Tree and non-tree models use library defaults unless specified.
    """
    if branch not in ("A", "V", "H"):
        raise ValueError(f"Unknown branch {branch!r}; expected one of ('A', 'V', 'H').")

    if name == "logistic_regression":
        if branch == "A":
            return LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        return LogisticRegression(C=0.05, max_iter=2000, random_state=seed)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=1)
    if name == "svm":
        return SVC(kernel="rbf", C=1.0, probability=True, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed)
    if name == "lightgbm":
        return lgb.LGBMClassifier(verbosity=-1, n_jobs=1, random_state=seed)
    if name == "xgboost":
        return xgb.XGBClassifier(n_jobs=1, eval_metric="logloss", random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=seed)

    raise ValueError(f"Unknown model {name!r}. Available: {list(ALL_MODELS)}")
