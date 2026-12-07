"""Curva de aprendizaje por personas: ¿mejora la precisión con más personas en el entrenamiento?

Fija un grupo de personas de prueba y entrena con 2, 5, 10, 20, ... personas distintas (RF, sin augmentation).
Uso:  python scripts/learning_curve.py [--data data/processed] [--test-persons 14]
Salida: consola y reports/curva_aprendizaje.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from lsc.config import DATA_PROCESSED, REPORTS_DIR  # noqa: E402
from lsc.dataset import load_raw, to_features  # noqa: E402
from lsc.training import MODELS, fit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PROCESSED)
    ap.add_argument("--test-persons", type=int, default=14)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    X, y, g = to_features(load_raw([args.data]))
    persons = np.unique(g)
    sizes = [s for s in (2, 5, 10, 20, 30, 40, 56) if s <= len(persons) - args.test_persons]
    results = {s: [] for s in sizes}
    for rep in range(args.repeats):
        rng = np.random.default_rng(rep)
        perm = rng.permutation(persons)
        test, pool = perm[:args.test_persons], perm[args.test_persons:]
        te = np.isin(g, test)
        for s in sizes:
            tr = np.isin(g, pool[:s])
            m = fit(MODELS["random_forest"], X[tr], y[tr], 0, rng)
            results[s].append(np.mean(m.predict(X[te]) == y[te]))
            print(f"rep {rep}: {s:2d} personas -> acc={results[s][-1]:.3f}", flush=True)

    print("\nPromedio:")
    for s in sizes:
        print(f"  {s:2d} personas: {np.mean(results[s]):.3f} ± {np.std(results[s]):.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(sizes, [np.mean(results[s]) for s in sizes], yerr=[np.std(results[s]) for s in sizes],
                marker="o", capsize=4)
    ax.set_xlabel("Personas en el entrenamiento")
    ax.set_ylabel(f"Accuracy en {args.test_persons} personas no vistas")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.set_title("Curva de aprendizaje (LSC70, Random Forest)")
    fig.tight_layout()
    REPORTS_DIR.mkdir(exist_ok=True)
    fig.savefig(REPORTS_DIR / "curva_aprendizaje.png", dpi=120)
    print(f"Gráfica en {REPORTS_DIR / 'curva_aprendizaje.png'}")


if __name__ == "__main__":
    main()
