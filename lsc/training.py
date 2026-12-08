"""Entrenamiento y evaluación compartidos por scripts/train.py y scripts/experiments.py."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import augment

MODELS = {
    "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=0),  # n_jobs bajo: poca RAM
    "mlp": make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800,
                                       early_stopping=True, random_state=0)),
}


def person_splits(y, groups, max_folds: int = 5):
    """Validación por persona: nadie del test aparece en el train.

    <= max_folds personas: leave-one-person-out. Más: GroupKFold(max_folds).
    1 persona: split aleatorio 80/20 (precisión inflada).
    """
    n = len(np.unique(groups))
    if n >= 2 and n <= max_folds:
        return "leave-one-person-out", list(LeaveOneGroupOut().split(y, y, groups))
    if n > max_folds:
        return f"group-{max_folds}-fold", list(GroupKFold(n_splits=max_folds).split(y, y, groups))
    print("AVISO: solo hay 1 persona -> split aleatorio, la precisión saldrá inflada.")
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=0)
    return "random-80/20", [(tr, te)]


def fit(model, X, y, n_aug: int, rng):
    Xa = np.concatenate([X, augment(X, n_aug, rng)]) if n_aug > 0 else X
    ya = np.concatenate([y] * (n_aug + 1)) if n_aug > 0 else y
    return clone(model).fit(Xa, ya)


def cross_validate(model, X, y, folds, n_aug: int, rng):
    y_true, y_pred = [], []
    for tr, te in folds:
        m = fit(model, X[tr], y[tr], n_aug, rng)
        y_true += list(y[te])
        y_pred += list(m.predict(X[te]))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "y_true": y_true, "y_pred": y_pred,
    }


def save_confusion(y_true, y_pred, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicha")
    ax.set_ylabel("Real")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def top_confusions(y_true, y_pred, k: int = 10):
    """Pares (real, predicha) más frecuentes entre los errores."""
    from collections import Counter
    errs = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    return errs.most_common(k)
