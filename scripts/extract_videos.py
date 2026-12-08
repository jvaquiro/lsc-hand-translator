"""Convierte videos grabados con el celular en datos de entrenamiento (mismo CSV que collect.py).

Grabar un video por seña y nombrarlo con la letra:  A.mp4, B.mp4, ..., NADA.mp4
(también sirve A_1.mp4, A_2.mp4 para varias tomas de la misma letra).

Uso:
    python scripts/extract_videos.py videos/andres --person andres
    python scripts/extract_videos.py videos/andres --person andres --rotate 90   # si salen de lado

Salida: data/raw/<persona>.csv
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from lsc.config import DATA_RAW, STATIC_LABELS  # noqa: E402
from lsc.dataset import SampleWriter  # noqa: E402
from lsc.tracker import HandTracker  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm"}
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def label_from_name(path: Path) -> str:
    return path.stem.split("_")[0].strip().upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--person", required=True)
    ap.add_argument("--every", type=int, default=2, help="Tomar 1 de cada N frames")
    ap.add_argument("--max-per-video", type=int, default=200)
    ap.add_argument("--skip", type=float, default=0.7, help="Segundos a descartar al inicio y al final")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    ap.add_argument("--max-width", type=int, default=960, help="Reducir resolución para ir más rápido")
    ap.add_argument("--exclude", default="", help="Letras a ignorar, separadas por coma (p. ej. NADA)")
    ap.add_argument("--all-labels", action="store_true", help="Guardar también letras fuera de STATIC_LABELS")
    args = ap.parse_args()

    videos = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        sys.exit(f"No hay videos en {args.folder}")
    exclude = {e.strip().upper() for e in args.exclude.split(",") if e.strip()}
    unknown = sorted({label_from_name(v) for v in videos} - set(STATIC_LABELS))
    if unknown and not args.all_labels:
        print(f"Se ignoran (no están en STATIC_LABELS): {unknown}")
        exclude |= set(unknown)
    videos = [v for v in videos if label_from_name(v) not in exclude]

    out = DATA_RAW / f"{args.person}.csv"
    writer = SampleWriter(out)
    saved, seen = Counter(), Counter()
    with HandTracker(static_images=True) as tracker:
        for v in videos:
            label = label_from_name(v)
            cap = cv2.VideoCapture(str(v))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
            start, end = int(args.skip * fps), n - int(args.skip * fps)
            i = 0
            while saved[v] < args.max_per_video:
                ok, frame = cap.read()
                if not ok:
                    break
                i += 1
                if i < start or i > end or i % args.every:
                    continue
                if args.rotate:
                    frame = cv2.rotate(frame, ROTATIONS[args.rotate])
                h, w = frame.shape[:2]
                if w > args.max_width:
                    s = args.max_width / w
                    frame = cv2.resize(frame, (int(w * s), int(h * s)))
                    h, w = frame.shape[:2]
                seen[v] += 1
                hands = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if hands:
                    writer.write(args.person, label, hands[0], w, h)
                    saved[v] += 1
            cap.release()
            rate = saved[v] / seen[v] if seen[v] else 0
            flag = "  <-- revisar (poca detección)" if rate < 0.6 else ""
            print(f"{v.name:20s} {label:5s} {saved[v]:4d}/{seen[v]:4d} frames con mano ({rate:.0%}){flag}", flush=True)
    writer.close()
    print(f"\nTotal: {sum(saved.values())} muestras en {out}")


if __name__ == "__main__":
    main()
