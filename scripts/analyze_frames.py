"""¿Los primeros frames de cada transición de LSC70 son ruido? Accuracy por índice de frame.

Validación por persona (GroupKFold 5) con Random Forest, sin augmentation (rápido).
Uso:  python scripts/analyze_frames.py [--data data/processed]
Salida: tabla en consola y reports/accuracy_por_frame.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from lsc.config import DATA_PROCESSED, REPORTS_DIR  # noqa: E402
from lsc.dataset import filter_frames, load_raw, to_features  # noqa: E402
from lsc.training import MODELS, fit, person_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PROCESSED)
    args = ap.parse_args()

    df = load_raw([args.data])
    df = df[df["frame"] >= 0].reset_index(drop=True)
    X, y, g = to_features(df)
    frames = df["frame"].to_numpy()
    _, folds = person_splits(y, g)
    rng = np.random.default_rng(0)

    # 1) Entrenar con todos los frames, medir acierto según el frame de prueba
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds:
        pred[te] = fit(MODELS["random_forest"], X[tr], y[tr], 0, rng).predict(X[te])
    correct = pred == y
    print("Entrenando con todos los frames -> accuracy según índice de frame de prueba:")
    per_frame = {}
    for f in sorted(np.unique(frames)):
        per_frame[f] = correct[frames == f].mean()
        print(f"  frame {f}: {per_frame[f]:.3f}  (n={int((frames == f).sum())})")

    # 2) Descartar frames iniciales en train y test
    print("\nDescartando frames iniciales (train y test):")
    for k in range(0, int(frames.max()) + 1):
        d = filter_frames(df, k)
        Xk, yk, gk = to_features(d)
        _, fk = person_splits(yk, gk)
        yt, yp = [], []
        for tr, te in fk:
            yt += list(yk[te])
            yp += list(fit(MODELS["random_forest"], Xk[tr], yk[tr], 0, rng).predict(Xk[te]))
        print(f"  min_frame={k}: accuracy={np.mean(np.array(yt) == np.array(yp)):.3f}  (n={len(yk)})", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(f) for f in per_frame], list(per_frame.values()), color="#4C72B0")
    ax.set_xlabel("Índice de frame en la transición (0 = inicio)")
    ax.set_ylabel("Accuracy (personas no vistas)")
    ax.set_ylim(0, 1)
    ax.set_title("LSC70: acierto por posición del frame")
    fig.tight_layout()
    REPORTS_DIR.mkdir(exist_ok=True)
    fig.savefig(REPORTS_DIR / "accuracy_por_frame.png", dpi=120)
    print(f"\nGráfica en {REPORTS_DIR / 'accuracy_por_frame.png'}")


if __name__ == "__main__":
    main()
