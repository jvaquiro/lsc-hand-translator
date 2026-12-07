"""Entrena y evalúa el clasificador de letras estáticas.

Uso:
    python scripts/train.py                       # todos los CSV de data/raw
    python scripts/train.py --augment 10
    python scripts/train.py --data data/raw --data data/processed   # varias carpetas

Evaluación por persona (nadie del test está en el train):
- 2 a 5 personas: leave-one-person-out. Más de 5: GroupKFold(5).
- 1 persona: split 80/20 estratificado (AVISO: precisión inflada).
Compara Random Forest vs MLP, guarda el mejor y la matriz de confusión en reports/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402

from lsc.config import CLASSIFIER_PATH, DATA_RAW, FEATURE_VERSION, REPORTS_DIR  # noqa: E402
from lsc.dataset import filter_frames, load_raw, to_features  # noqa: E402
from lsc.training import (MODELS, cross_validate, fit, person_splits,  # noqa: E402
                          save_confusion, top_confusions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, action="append", help="Carpeta con CSV (repetible)")
    ap.add_argument("--out", type=Path, default=CLASSIFIER_PATH)
    ap.add_argument("--augment", type=int, default=5, help="Copias aumentadas por muestra")
    ap.add_argument("--min-frame", type=int, default=0,
                    help="Descartar frames de transición con índice menor (datasets de secuencias como LSC70)")
    args = ap.parse_args()

    df = filter_frames(load_raw(args.data or [DATA_RAW]), args.min_frame)
    X, y, groups = to_features(df)
    labels = sorted(np.unique(y))
    print(f"{len(X)} muestras | {len(labels)} clases | {len(np.unique(groups))} personas")

    scheme, folds = person_splits(y, groups)
    rng = np.random.default_rng(0)
    results = {}
    for name, model in MODELS.items():
        r = cross_validate(model, X, y, folds, args.augment, rng)
        results[name] = r
        print(f"[{scheme}] {name}: accuracy = {r['accuracy']:.3f} | f1_macro = {r['f1_macro']:.3f}")

    best = max(results, key=lambda k: results[k]["accuracy"])
    r = results[best]
    print(f"\nMejor: {best}\n")
    print(classification_report(r["y_true"], r["y_pred"], zero_division=0))
    print("Confusiones más frecuentes (real -> predicha):")
    for (t, p), n in top_confusions(r["y_true"], r["y_pred"]):
        print(f"  {t} -> {p}: {n}")

    REPORTS_DIR.mkdir(exist_ok=True)
    save_confusion(r["y_true"], r["y_pred"], labels, REPORTS_DIR / "confusion_matrix.png",
                   f"{best} ({scheme}) acc={r['accuracy']:.3f}")
    (REPORTS_DIR / "metrics.json").write_text(json.dumps({
        "scheme": scheme, "n_samples": int(len(X)), "n_persons": int(len(np.unique(groups))),
        "augment": args.augment, "min_frame": args.min_frame,
        "accuracy": {k: v["accuracy"] for k, v in results.items()},
        "f1_macro": {k: v["f1_macro"] for k, v in results.items()}, "best": best,
    }, indent=2), encoding="utf-8")

    final = fit(MODELS[best], X, y, args.augment, rng)   # modelo final con todos los datos
    args.out.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "labels": labels, "feature_version": FEATURE_VERSION,
                 "name": best, "scheme": scheme}, args.out)
    print(f"Modelo guardado en {args.out}; reportes en {REPORTS_DIR}")


if __name__ == "__main__":
    main()
