"""Entrena y evalúa el clasificador de letras estáticas.

Uso:
    python scripts/train.py                 # todos los CSV de data/raw
    python scripts/train.py --augment 10

Evaluación:
- Con >= 2 personas: leave-one-person-out (se prueba con alguien que el modelo no vio).
- Con 1 persona: split 80/20 estratificado (AVISO: precisión inflada).
Compara Random Forest vs MLP, guarda el mejor y la matriz de confusión en reports/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut, train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from lsc.config import CLASSIFIER_PATH, DATA_RAW, FEATURE_VERSION, REPORTS_DIR  # noqa: E402
from lsc.dataset import load_raw, to_features  # noqa: E402
from lsc.features import augment  # noqa: E402

MODELS = {
    "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
    "mlp": make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800,
                                       early_stopping=True, random_state=0)),
}


def splits(y, groups):
    if len(np.unique(groups)) >= 2:
        return "leave-one-person-out", list(LeaveOneGroupOut().split(y, y, groups))
    print("AVISO: solo hay 1 persona -> split aleatorio, la precisión saldrá inflada.")
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=0)
    return "random-80/20", [(tr, te)]


def fit(model, X, y, n_aug, rng):
    Xa = np.concatenate([X, augment(X, n_aug, rng)])
    ya = np.concatenate([y] * (n_aug + 1))
    return clone(model).fit(Xa, ya)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_RAW)
    ap.add_argument("--out", type=Path, default=CLASSIFIER_PATH)
    ap.add_argument("--augment", type=int, default=5, help="Copias aumentadas por muestra")
    args = ap.parse_args()

    df = load_raw(args.data)
    X, y, groups = to_features(df)
    labels = sorted(np.unique(y))
    print(f"{len(X)} muestras | {len(labels)} clases | personas: {sorted(np.unique(groups))}")

    scheme, folds = splits(y, groups)
    rng = np.random.default_rng(0)
    results = {}
    for name, model in MODELS.items():
        y_true, y_pred = [], []
        for tr, te in folds:
            m = fit(model, X[tr], y[tr], args.augment, rng)
            y_true += list(y[te])
            y_pred += list(m.predict(X[te]))
        acc = accuracy_score(y_true, y_pred)
        results[name] = {"accuracy": acc, "y_true": y_true, "y_pred": y_pred}
        print(f"[{scheme}] {name}: accuracy = {acc:.3f}")

    best = max(results, key=lambda k: results[k]["accuracy"])
    r = results[best]
    print(f"\nMejor: {best}\n")
    print(classification_report(r["y_true"], r["y_pred"], zero_division=0))

    REPORTS_DIR.mkdir(exist_ok=True)
    save_confusion(r["y_true"], r["y_pred"], labels, REPORTS_DIR / "confusion_matrix.png",
                   f"{best} ({scheme}) acc={r['accuracy']:.3f}")
    (REPORTS_DIR / "metrics.json").write_text(json.dumps({
        "scheme": scheme, "n_samples": int(len(X)), "persons": sorted(map(str, np.unique(groups))),
        "accuracy": {k: v["accuracy"] for k, v in results.items()}, "best": best,
    }, indent=2), encoding="utf-8")

    final = fit(MODELS[best], X, y, args.augment, rng)   # modelo final con todos los datos
    args.out.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "labels": labels, "feature_version": FEATURE_VERSION,
                 "name": best, "scheme": scheme}, args.out)
    print(f"Modelo guardado en {args.out}; reportes en {REPORTS_DIR}")


if __name__ == "__main__":
    main()
