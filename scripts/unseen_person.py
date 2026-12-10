"""Acierto con una persona nueva: deja fuera cada persona propia y entrena sin ella.

Configuraciones (test = todos los frames de la persona dejada fuera):
- publico:             solo LSC70
- otros propios:       solo las demás personas grabadas con celular
- publico+otros xK:    LSC70 + demás personas propias reforzadas (como el modelo de demo)

Uso:
    python scripts/unseen_person.py
Salida: reports/persona_nueva.md
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402

from lsc.config import DATA_PROCESSED, DATA_RAW, REPORTS_DIR  # noqa: E402
from lsc.dataset import load_raw, to_features  # noqa: E402
from lsc.features import augment  # noqa: E402
from lsc.training import MODELS, fit  # noqa: E402

BOOST = 8


def main():
    Xo, yo, go = to_features(load_raw([DATA_RAW]))
    Xp, yp, _ = to_features(load_raw([DATA_PROCESSED]))
    rng = np.random.default_rng(0)
    people = sorted(np.unique(go))
    if len(people) < 2:
        sys.exit("Hacen falta al menos 2 personas en data/raw")

    rows = []
    for person in people:
        te, tr = go == person, go != person
        Xr, yr = Xo[tr], yo[tr]
        configs = {
            "publico": (Xp, yp),
            "otros propios": (Xr, yr),
            f"publico+otros x{BOOST + 1}": (
                np.concatenate([Xp, Xr, augment(Xr, BOOST, rng)]),
                np.concatenate([yp, yr, np.tile(yr, BOOST)])),
        }
        for name, (Xt, yt) in configs.items():
            model = fit(MODELS["random_forest"], Xt, yt, 0, rng)
            ok = np.isin(yo[te], np.unique(yt))
            acc = accuracy_score(yo[te][ok], model.predict(Xo[te][ok]))
            rows.append((person, name, int(ok.sum()), acc))
            print(f"{person:10s} {name:22s} n={ok.sum():5d} acc={acc:.3f}", flush=True)
            del model
            gc.collect()

    names = list(dict.fromkeys(r[1] for r in rows))
    md = ["| persona de prueba | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for person in people:
        accs = {r[1]: r[3] for r in rows if r[0] == person}
        md.append(f"| {person} | " + " | ".join(f"{accs[n]:.3f}" for n in names) + " |")
    means = [np.mean([r[3] for r in rows if r[1] == n]) for n in names]
    md.append("| **promedio** | " + " | ".join(f"**{m:.3f}**" for m in means) + " |")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "persona_nueva.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
