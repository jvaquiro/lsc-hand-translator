"""Tabla de resultados para el informe.

Compara: modelo (RF vs MLP) × augmentation (0/5/10) × fuente de datos:
- propio:      data/raw        (validación por persona)
- publico:     data/processed  (LSC70 u otro; validación por persona)
- combinado:   ambos           (validación por persona)
- pub->propio: entrena con público, prueba con propio (¿generaliza a nuestras manos?)

Uso:
    python scripts/experiments.py
    python scripts/experiments.py --augment 0 5 --models random_forest

Salida: reports/experiments.csv y reports/experiments.md (tabla lista para pegar).
"""
import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from lsc.config import DATA_PROCESSED, DATA_RAW, REPORTS_DIR  # noqa: E402
from lsc.dataset import filter_frames, load_raw, to_features  # noqa: E402
from lsc.features import augment  # noqa: E402
from lsc.training import MODELS, cross_validate, fit, person_splits  # noqa: E402

def load(dirs, min_frame=0):
    try:
        return to_features(filter_frames(load_raw(dirs), min_frame))
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augment", type=int, nargs="+", default=[0, 5, 10])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--own", type=Path, default=DATA_RAW)
    ap.add_argument("--public", type=Path, default=DATA_PROCESSED)
    ap.add_argument("--min-frame", type=int, default=0,
                    help="Descartar frames de transición con índice menor (datasets de secuencias como LSC70)")
    args = ap.parse_args()

    own, pub = load([args.own]), load([args.public], args.min_frame)
    sources = {}
    if own is not None:
        sources["propio"] = own
    if pub is not None:
        sources["publico"] = pub
    if own is not None and pub is not None:
        sources["combinado"] = tuple(np.concatenate([a, b]) for a, b in zip(own, pub))
    if not sources:
        sys.exit("No hay datos en data/raw ni en data/processed")

    rows = []
    rng = np.random.default_rng(0)
    for src, (X, y, g) in sources.items():
        scheme, folds = person_splits(y, g)
        for m in args.models:
            for n_aug in args.augment:
                r = cross_validate(MODELS[m], X, y, folds, n_aug, rng)
                rows.append((src, scheme, len(np.unique(g)), len(X), m, n_aug, r["accuracy"], r["f1_macro"]))
                print(f"{src:10s} {m:14s} aug={n_aug:2d}  acc={r['accuracy']:.3f}  f1={r['f1_macro']:.3f}", flush=True)

    if own is not None and pub is not None:
        (Xo, yo, go), (Xp, yp, gp) = own, pub
        common = np.isin(yo, np.unique(yp))
        for m in args.models:
            for n_aug in args.augment:
                model = fit(MODELS[m], Xp, yp, n_aug, rng)
                pred = model.predict(Xo[common])
                acc = accuracy_score(yo[common], pred)
                f1 = f1_score(yo[common], pred, average="macro", zero_division=0)
                rows.append(("pub->propio", "train público / test propio", len(np.unique(go)),
                             int(common.sum()), m, n_aug, acc, f1))
                print(f"pub->propio {m:14s} aug={n_aug:2d}  acc={acc:.3f}  f1={f1:.3f}", flush=True)

    if own is not None:
        # Personalización: 1ª mitad de cada video propio para entrenar, 2ª mitad para probar.
        # Split temporal (no aleatorio) para que frames casi idénticos no queden a ambos lados.
        Xo, yo, go = own
        pos = np.zeros(len(yo))
        for key in set(zip(go, yo)):
            idx = np.where((go == key[0]) & (yo == key[1]))[0]
            pos[idx] = np.arange(len(idx)) / len(idx)
        tr, te = pos < 0.5, pos >= 0.5
        configs = {"pers. solo propio": (Xo[tr], yo[tr])}
        if pub is not None:
            Xp, yp, _ = pub
            configs["pers. publico"] = (Xp, yp)
            configs["pers. publico+propio"] = (np.concatenate([Xp, Xo[tr]]), np.concatenate([yp, yo[tr]]))
            boost = 8
            configs[f"pers. publico+propio x{boost + 1}"] = (
                np.concatenate([Xp, Xo[tr], augment(Xo[tr], boost, rng)]),
                np.concatenate([yp, yo[tr], np.tile(yo[tr], boost)]))
        for name, (Xt, yt) in configs.items():
            for m in args.models:
                for n_aug in args.augment:
                    model = fit(MODELS[m], Xt, yt, n_aug, rng)
                    ok = np.isin(yo[te], np.unique(yt))
                    pred = model.predict(Xo[te][ok])
                    acc = accuracy_score(yo[te][ok], pred)
                    f1 = f1_score(yo[te][ok], pred, average="macro", zero_division=0)
                    rows.append((name, "test: 2ª mitad de videos propios", len(np.unique(go)),
                                 int(ok.sum()), m, n_aug, acc, f1))
                    print(f"{name:22s} {m:14s} aug={n_aug:2d}  acc={acc:.3f}  f1={f1:.3f}", flush=True)
                    del model
                    gc.collect()   # cada RF ocupa ~1 GB: liberar antes del siguiente

    REPORTS_DIR.mkdir(exist_ok=True)
    header = ["fuente", "validacion", "personas", "muestras", "modelo", "augment", "accuracy", "f1_macro"]
    with open(REPORTS_DIR / "experiments.csv", "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in rows]
    (REPORTS_DIR / "experiments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nTabla en {REPORTS_DIR / 'experiments.md'}")


if __name__ == "__main__":
    main()
