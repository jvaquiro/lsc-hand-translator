"""Extrae keypoints de un dataset de imágenes (p. ej. LSC70) al mismo formato CSV de collect.py.

Estructura esperada: <root>/.../<persona>/<seña>/*.jpg  (seña = carpeta padre, persona = abuela)
Si el dataset usa otro orden, invertir con --swap (persona = padre, seña = abuela).

Uso:
    python scripts/extract_images.py data/external/lsc70/LSC70/LSC70ANH --prefix lsc70 --dry-run
    python scripts/extract_images.py data/external/lsc70/LSC70/LSC70ANH --prefix lsc70

Salida: data/processed/<prefix>_<persona>.csv  (un CSV por persona, para validar por persona).
Las imágenes son de la cámara del celular sin espejar: se espejan para que MediaPipe asigne
bien la mano. Las imágenes pequeñas (p. ej. 120x120) se amplían y se les añade borde,
porque el detector de palma falla si la mano llena toda la imagen.
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lsc.config import ROOT, STATIC_LABELS  # noqa: E402
from lsc.dataset import SampleWriter  # noqa: E402
from lsc.tracker import HandTracker  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def prepare(img: np.ndarray, flip: bool) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) < 300:
        s = 256 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
        pad = img.shape[0] // 3
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    if flip:
        img = cv2.flip(img, 1)
    return img


def frame_index(p: Path) -> int:
    """Per01_A_3.jpg -> 3 (posición en la transición de 6 frames de LSC70)."""
    try:
        return int(p.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def normalize_label(name: str) -> str:
    return name.strip().upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--prefix", default="ext", help="Prefijo para el id de persona")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--swap", action="store_true", help="persona = carpeta padre, seña = abuela")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--all-labels", action="store_true", help="No filtrar por STATIC_LABELS")
    ap.add_argument("--dry-run", action="store_true", help="Solo listar personas y señas encontradas")
    args = ap.parse_args()

    groups = defaultdict(list)
    for p in sorted(args.root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        label_dir, person_dir = p.parent.name, p.parent.parent.name
        if args.swap:
            label_dir, person_dir = person_dir, label_dir
        groups[(person_dir, normalize_label(label_dir))].append(p)

    persons = sorted({k[0] for k in groups})
    labels = Counter(k[1] for k in groups)
    print(f"{sum(map(len, groups.values()))} imágenes | {len(persons)} personas | {len(labels)} señas")
    print("Señas encontradas:", sorted(labels))
    print("Ejemplo de personas:", persons[:8])
    keep = set(labels) if args.all_labels else set(STATIC_LABELS) & set(labels)
    print("Se usarán:", sorted(keep))
    missing = set(STATIC_LABELS) - set(labels) - {"NADA"}
    if missing:
        print("No están en el dataset:", sorted(missing))
    if args.dry_run:
        return

    ok_count, total = Counter(), Counter()
    writers = {}
    with HandTracker(static_images=True, min_conf=0.3) as tracker:
        for i, ((person, label), paths) in enumerate(sorted(groups.items())):
            if label not in keep:
                continue
            pid = f"{args.prefix}_{person}".replace(" ", "_")
            if pid not in writers:
                writers[pid] = SampleWriter(args.out / f"{pid}.csv")
            for p in paths:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                img = prepare(img, flip=not args.no_flip)
                total[label] += 1
                hands = tracker.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if hands:
                    h, w = img.shape[:2]
                    writers[pid].write(pid, label, hands[0], w, h, frame=frame_index(p))
                    ok_count[label] += 1
            if i % 50 == 0:
                print(f"  {i}/{len(groups)} grupos ...", flush=True)
    for w in writers.values():
        w.close()

    print("\nTasa de detección de mano por seña:")
    for lab in sorted(total):
        print(f"  {lab:5s} {ok_count[lab]:5d}/{total[lab]:5d} ({ok_count[lab] / total[lab]:.0%})")
    print(f"Total: {sum(ok_count.values())}/{sum(total.values())}. CSV en {args.out}")


if __name__ == "__main__":
    main()
